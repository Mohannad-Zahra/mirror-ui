#!/usr/bin/env node
// ISSUE-039 (GitHub #40): headless screenshot of a rendered page at an exact viewport.
//
// Contract (one JSON object in, one JSON object out):
//   stdin : {"url": "...", "viewport_width": 1280, "viewport_height": 800,
//            "output_path": "shot.png", "timeout_ms": 30000, "full_page": false,
//            "collect_boxes": false}
//   stdout: {"screenshot_path": "...", "width": 1280, "height": 800, "navigation_ms": 812,
//            "boxes": {"header": {"x": 0, "y": 0, "w": 1280, "h": 64}}}   // with collect_boxes
//           {"error": "timeout", "detail": "..."}                    -> exit 1, no file written
//
// Why `networkidle` and then some: React renders after the JS bundle runs, so `load` is too early
// and even `networkidle` can fire before a webfont swaps in. The tool waits for
// `document.fonts.ready` and two animation frames on top, which is what makes two consecutive
// screenshots of the same page identical — the correction loop compares images, so a screenshot
// that flickers is a false regression.
//
// The PNG is re-read after it is written and its IHDR chunk is parsed: the reported width/height
// are the file's real dimensions, not the ones that were asked for. A viewport mismatch is a hard
// error here rather than a silently scaled score downstream.
import { chromium } from "playwright";
import { existsSync, mkdirSync, readFileSync, rmSync, statSync } from "node:fs";
import path from "node:path";
import readline from "node:readline";

const MAX_ATTEMPTS = 3;                 // see the note on worst-case runtime in tools/README.md
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_VIEWPORT = { width: 1280, height: 800 };

function done(payload, code) {
  process.stdout.write(`${JSON.stringify(payload)}\n`);
  process.exit(code);
}

// One JSON line, not the whole stream: the caller writes the request and may leave stdin open.
// (Waiting for EOF made this tool hang behind any orchestrator that keeps the pipe alive — the
// render tool next to it depends on stdin staying open for its whole lifetime.)
async function readRequest() {
  if (process.stdin.isTTY) return "";
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (line.trim()) {
      rl.close();
      return line;
    }
  }
  return "";
}

function pngSize(file) {
  const buffer = readFileSync(file);
  const signature = buffer.subarray(0, 8).toString("hex");
  if (signature !== "89504e470d0a1a0a") return null;          // not a PNG
  if (buffer.subarray(12, 16).toString("ascii") !== "IHDR") return null;
  return { width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20), bytes: statSync(file).size };
}

async function settle(page) {
  await page.evaluate(async () => {
    if (document.fonts && document.fonts.ready) await document.fonts.ready;
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
}

// "networkidle" is not "the app rendered". Measured: a page photographed straight after it can be
// a single colour — Vite reloads the page when its dependency optimizer finishes, and a shot taken
// in that window is a blank frame that still passes every size check. So the shot is only taken
// once something is mounted, and a reload (which wipes the marker below) restarts the wait.
const PAGE_MARKER = "__mirrorUiShotPage";

async function isMounted(page) {
  return page.evaluate(() => {
    const root = document.getElementById("root");
    const node = root || document.body;
    return Boolean(node) && node.childElementCount > 0;
  });
}

async function readBoxes(page) {
  return page.evaluate(() => {
    const out = {};
    const duplicates = [];
    for (const element of document.querySelectorAll("[data-uir-id]")) {
      const id = element.dataset.uirId;
      if (!id) continue;
      if (Object.prototype.hasOwnProperty.call(out, id)) {
        duplicates.push(id);                       // a tag written twice: the first one is the node
        continue;
      }
      const rect = element.getBoundingClientRect();
      out[id] = {
        x: rect.left + window.scrollX,
        y: rect.top + window.scrollY,
        w: rect.width,
        h: rect.height,
      };
    }
    return { boxes: out, duplicates };
  });
}

async function readTelemetry(page) {
  return page.evaluate(() => {
    const renderedTexts = [];
    const seenTexts = new Set();
    const isVisible = (el) => {
      if (!el || el.nodeType !== 1) return false;
      const style = window.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") === 0) {
        return false;
      }
      return true;
    };
    const pushText = (raw) => {
      const text = String(raw || "").replace(/\s+/g, " ").trim();
      if (text && !seenTexts.has(text)) {
        seenTexts.add(text);
        renderedTexts.push(text);
      }
    };

    if (document.body) {
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let node = walker.nextNode();
      while (node) {
        const parent = node.parentElement;
        if (parent && !["SCRIPT", "STYLE", "NOSCRIPT"].includes(parent.tagName) && isVisible(parent)) {
          const rect = parent.getBoundingClientRect();
          if (rect.width > 0 && rect.height > 0) {
            pushText(node.nodeValue);
          }
        }
        node = walker.nextNode();
      }
      for (const el of document.querySelectorAll("input[placeholder], textarea[placeholder]")) {
        if (isVisible(el)) {
          pushText(el.getAttribute("placeholder"));
        }
      }
    }

    const domStyles = {};
    for (const element of document.querySelectorAll("[data-uir-id]")) {
      const id = element.dataset.uirId;
      if (!id || Object.prototype.hasOwnProperty.call(domStyles, id)) continue;
      const style = window.getComputedStyle(element);
      const rect = element.getBoundingClientRect();
      domStyles[id] = {
        backgroundColor: style.backgroundColor,
        color: style.color,
        fontSize: style.fontSize,
        fontWeight: style.fontWeight,
        borderRadius: style.borderRadius,
        borderColor: style.borderColor,
        width: rect.width,
        height: rect.height,
      };
    }

    const bodyText = document.body ? (document.body.innerText || "").trim() : "";
    const root = document.getElementById("root") || document.body;
    const rootRect = root ? root.getBoundingClientRect() : { width: 0, height: 0 };
    const hasPaintedRoot = Boolean(root && root.childElementCount > 0 && rootRect.width > 0 && rootRect.height > 0);
    const isBlankPage = bodyText.length === 0 && !hasPaintedRoot;

    return {
      rendered_texts: renderedTexts,
      dom_styles: domStyles,
      is_blank_page: isBlankPage,
    };
  });
}

async function waitForRenderedPage(page, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await isMounted(page)) {
      await page.evaluate((marker) => {
        window[marker] = true;
      }, PAGE_MARKER);
      await settle(page);
      await page.waitForTimeout(250);
      const stillThere = await page.evaluate((marker) => window[marker] === true, PAGE_MARKER);
      if (stillThere && (await isMounted(page))) return true;
    } else {
      await page.waitForTimeout(100);
    }
  }
  return false;
}

async function main() {
  let request;
  try {
    const raw = await readRequest();
    request = raw.trim() ? JSON.parse(raw) : {};
  } catch (err) {
    return done({ error: `invalid JSON on stdin: ${err.message}` }, 2);
  }

  const url = request.url;
  if (!url) return done({ error: "url is required" }, 2);

  const width = Number(request.viewport_width ?? request.viewportWidth ?? DEFAULT_VIEWPORT.width);
  const height = Number(request.viewport_height ?? request.viewportHeight ?? DEFAULT_VIEWPORT.height);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    return done({ error: `invalid viewport ${width}x${height}` }, 2);
  }

  const outputPath = request.output_path || request.outputPath;
  if (!outputPath) return done({ error: "output_path is required" }, 2);
  const target = path.resolve(outputPath);
  mkdirSync(path.dirname(target), { recursive: true });

  // A stale screenshot from an earlier attempt must never be mistaken for this run's output.
  if (existsSync(target)) rmSync(target);

  const timeoutMs = Number(request.timeout_ms ?? request.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  const fullPage = Boolean(request.full_page ?? request.fullPage);
  // Off by default: in this pipeline a blank page is a failure, not a design.
  const allowBlank = Boolean(request.allow_blank ?? request.allowBlank);
  // Opt-in: the correction loop (ISSUE-041) needs the boxes, a plain screenshot request does not.
  const collectBoxes = Boolean(request.collect_boxes ?? request.collectBoxes);

  let browser = null;
  const startedAt = Date.now();
  try {
    browser = await chromium.launch({
      headless: true,
      // Containers and CI images run as root; without this Chromium refuses to start.
      args: ["--no-sandbox", "--disable-dev-shm-usage", "--hide-scrollbars"],
    });
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
      reducedMotion: "reduce",        // stable screenshots, and the loop never compares animation
    });
    const page = await context.newPage();
    const pageErrors = [];
    page.on("pageerror", (err) => {
      pageErrors.push(String((err && err.message) || err));
    });
    page.on("console", (msg) => {
      if (msg.type() === "error") {
        pageErrors.push(`console.error: ${msg.text()}`);
      }
    });
    const navigationStart = Date.now();
    let renders = 0;
    // A reload caused by Vite's dependency optimizer lands mid-wait; retry the navigation rather
    // than photographing whatever state that leaves behind.
    for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
      await page.goto(url, { waitUntil: "networkidle", timeout: timeoutMs });
      if (await waitForRenderedPage(page, Math.max(2000, timeoutMs / 3))) {
        renders = attempt;
        break;
      }
      if (attempt === MAX_ATTEMPTS) {
        // A blank frame is kept for debugging, but never at `output_path`: a caller that checks
        // "does the file exist?" instead of the exit code would score an empty page, which is the
        // failure this whole tool exists to prevent. `shot.blank.png` cannot be mistaken for one.
        const blankTarget = target.replace(/\.png$/i, "") + ".blank.png";
        const blankTelemetry = await readTelemetry(page).catch(() => ({
          rendered_texts: [],
          dom_styles: {},
          is_blank_page: true,
        }));
        await page.screenshot({ path: blankTarget, fullPage, animations: "disabled" });
        await browser.close();
        browser = null;
        if (!allowBlank) {
          return done(
            {
              error: `nothing rendered at ${url} — the page stayed empty, so the screenshot ` +
                "would score as a blank design (pass allow_blank to keep it)",
              debug_path: blankTarget,
              mounted: false,
              console_errors: pageErrors,
              page_errors: pageErrors,
              rendered_texts: blankTelemetry.rendered_texts,
              dom_styles: blankTelemetry.dom_styles,
              is_blank_page: blankTelemetry.is_blank_page,
              ...(pageErrors.length ? { detail: pageErrors.join(" | ") } : {}),
            },
            1,
          );
        }
        return done(
          {
            screenshot_path: blankTarget,
            width,
            height,
            mounted: false,
            renders: 0,
            console_errors: pageErrors,
            page_errors: pageErrors,
            rendered_texts: blankTelemetry.rendered_texts,
            dom_styles: blankTelemetry.dom_styles,
            is_blank_page: blankTelemetry.is_blank_page,
            warnings: ["the page never rendered any content"],
          },
          0,
        );
      }
    }
    const navigationMs = Date.now() - navigationStart;

    // ISSUE-041 asks the page where things actually landed: one box per `[data-uir-id]`, in document
    // coordinates. Read here, while the page is open — a second boot would cost another Vite start
    // and could photograph a different render.
    const boxes = collectBoxes ? await readBoxes(page) : null;
    const telemetry = await readTelemetry(page);

    await page.screenshot({ path: target, fullPage, animations: "disabled" });
    await browser.close();
    browser = null;

    const size = pngSize(target);
    if (!size) return done({ error: `the file written at ${target} is not a PNG` }, 1);
    const expectedWidth = width;
    const expectedHeight = fullPage ? null : height;     // full-page height depends on the content
    if (size.width !== expectedWidth || (expectedHeight !== null && size.height !== expectedHeight)) {
      return done(
        {
          error: `screenshot is ${size.width}x${size.height}, expected ${expectedWidth}x` +
            `${expectedHeight ?? "content"}`,
          screenshot_path: target,
        },
        1,
      );
    }

    return done(
      {
        screenshot_path: target,
        width: size.width,
        height: size.height,
        bytes: size.bytes,
        navigation_ms: navigationMs,
        renders,
        mounted: true,
        console_errors: pageErrors,
        page_errors: pageErrors,
        rendered_texts: telemetry.rendered_texts,
        dom_styles: telemetry.dom_styles,
        is_blank_page: telemetry.is_blank_page,
        ...(boxes
          ? { boxes: boxes.boxes, box_count: Object.keys(boxes.boxes).length,
              duplicate_ids: boxes.duplicates }
          : {}),
      },
      0,
    );
  } catch (err) {
    const message = String((err && err.message) || err);
    const timedOut = /timeout|Timeout/i.test(message) || (err && err.name === "TimeoutError");
    return done(
      {
        error: timedOut ? "timeout" : `screenshot failed: ${message.split("\n")[0]}`,
        detail: message.split("\n").slice(0, 3).join(" | "),
        url,
      },
      1,
    );
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (startedAt && existsSync(target) && !pngSize(target)) rmSync(target, { force: true });
  }
}

main().catch((err) => done({ error: String((err && err.stack) || err) }, 1));
