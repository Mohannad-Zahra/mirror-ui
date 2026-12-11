// Tests for playwright_shoot.mjs (ISSUE-039 / GitHub #40).
// Run from tools/:  npm install && npx playwright install chromium && npm test
//
// The suite serves its own page, so it never needs Vite: it tests the screenshot contract, and
// `tests/test_playwright_shoot.py` covers the real render → shoot path.
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "..", "playwright_shoot.mjs");
const workdir = mkdtempSync(join(tmpdir(), "shoot-"));

const PAGE = `<!doctype html>
<html><head><style>
  html,body{margin:0;background:#0f172a}
  .box{width:100%;height:100%;display:flex;align-items:center;justify-content:center;
       color:#fff;font:600 32px system-ui}
</style></head>
<body><div class="box">rendered</div></body></html>`;

let server;
let origin;

before(async () => {
  server = createServer((req, res) => {
    res.writeHead(200, { "content-type": "text/html" });
    res.end(PAGE);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
});

after(() => server && server.close());

function run(request, { timeoutMs = 120_000 } = {}) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [SCRIPT], { stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      resolve({ code: "timeout", payload: { error: `no answer in ${timeoutMs}ms ${stderr}` } });
    }, timeoutMs);
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      resolve({ code, payload: JSON.parse(stdout.trim() || "{}") });
    });
    child.stdin.end(JSON.stringify(request));
  });
}

function pngSize(file) {
  const buffer = readFileSync(file);
  assert.equal(buffer.subarray(0, 8).toString("hex"), "89504e470d0a1a0a", "not a PNG");
  return { width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20) };
}

test("a rendered page is captured at the requested viewport", async () => {
  const output = join(workdir, "shot-1280x800.png");
  const { code, payload } = await run({
    url: origin,
    viewport_width: 1280,
    viewport_height: 800,
    output_path: output,
  });
  assert.equal(code, 0, JSON.stringify(payload));
  assert.equal(payload.width, 1280);
  assert.equal(payload.height, 800);
  assert.ok(existsSync(output));
  assert.deepEqual(pngSize(output), { width: 1280, height: 800 });
});

test("a second viewport produces a different image at the right dimensions", async () => {
  const output = join(workdir, "shot-375x812.png");
  const { code, payload } = await run({
    url: origin,
    viewport_width: 375,
    viewport_height: 812,
    output_path: output,
  });
  assert.equal(code, 0, JSON.stringify(payload));
  assert.deepEqual(pngSize(output), { width: 375, height: 812 });
});

test("the same page twice gives a byte-identical screenshot", async () => {
  // The correction loop compares images; a screenshot that flickers reads as a regression.
  const first = join(workdir, "stable-1.png");
  const second = join(workdir, "stable-2.png");
  const request = { url: origin, viewport_width: 640, viewport_height: 480 };
  await run({ ...request, output_path: first });
  await run({ ...request, output_path: second });
  assert.equal(readFileSync(first).toString("base64"), readFileSync(second).toString("base64"));
});

test("a page that never loads is a timeout, with no file written", async () => {
  const output = join(workdir, "never.png");
  const { code, payload } = await run({
    url: "http://10.255.255.1:81/",           // non-routable: the navigation never settles
    viewport_width: 400,
    viewport_height: 300,
    output_path: output,
    timeout_ms: 3000,
  });
  assert.equal(code, 1);
  assert.equal(payload.error, "timeout");
  assert.equal(existsSync(output), false, "a failed shot must not leave a file behind");
});

test("a stale file from an earlier attempt is not mistaken for this run", async () => {
  const output = join(workdir, "stale.png");
  writeFileSync(output, "old bytes");
  const { code } = await run({
    url: "http://10.255.255.1:81/",
    viewport_width: 400,
    viewport_height: 300,
    output_path: output,
    timeout_ms: 3000,
  });
  assert.equal(code, 1);
  assert.equal(existsSync(output), false);
});

test("bad requests are exit code 2", async () => {
  assert.equal((await run({ viewport_width: 100, viewport_height: 100 })).code, 2);
  assert.equal((await run({ url: origin, viewport_width: 0, output_path: join(workdir, "x.png") })).code, 2);
  assert.equal((await run({ url: origin, viewport_width: 100, viewport_height: 100 })).code, 2);
});

// --- a blank page is not a screenshot ----------------------------------------

const EMPTY_PAGE =
  "data:text/html,<html><body><div id='root'></div></body></html>";

test("a page that never renders is an error, not a blank screenshot", async () => {
  // Measured: a shot taken right after "networkidle" can be a single colour, because Vite reloads
  // the page when its dependency optimizer finishes. A blank frame that passes every size check is
  // the worst possible output: it looks like a successful render and scores like a broken design.
  const output = join(workdir, "blank.png");
  const { code, payload } = await run({
    url: EMPTY_PAGE,
    viewport_width: 400,
    viewport_height: 300,
    output_path: output,
    timeout_ms: 1200,
  });
  assert.equal(code, 1);
  assert.equal(payload.mounted, false);
  assert.match(payload.error, /nothing rendered/);
  // The frame is kept for debugging — but never at `output_path`. A caller that checks
  // "does the file exist?" instead of the exit code must not be able to score a blank page.
  assert.equal(existsSync(output), false, "a failed run wrote to the output path");
  assert.match(payload.debug_path, /blank\.png$/);
  assert.equal(existsSync(payload.debug_path), true);
  assert.equal(payload.screenshot_path, undefined);
});

test("allow_blank keeps the shot and says it was empty", async () => {
  const output = join(workdir, "blank-allowed.png");
  const { code, payload } = await run({
    url: EMPTY_PAGE,
    viewport_width: 400,
    viewport_height: 300,
    output_path: output,
    timeout_ms: 1200,
    allow_blank: true,
  });
  assert.equal(code, 0);
  assert.equal(payload.mounted, false);
  assert.match(String(payload.warnings), /never rendered/);
  assert.match(payload.screenshot_path, /blank\.png$/, "still not at the requested output path");
  assert.equal(existsSync(output), false);
});

test("a rendered page reports that it rendered", async () => {
  const output = join(workdir, "mounted.png");
  const { code, payload } = await run({
    url: origin,
    viewport_width: 400,
    viewport_height: 300,
    output_path: output,
  });
  assert.equal(code, 0);
  assert.equal(payload.mounted, true);
  assert.ok(payload.renders >= 1);
});

// --- ISSUE-041: the boxes the comparison stage reads --------------------------

const TAGGED_PAGE = `<!doctype html>
<html><head><style>
  html,body{margin:0;background:#fff}
  header{display:block;height:64px;background:#eee}
  .card{margin-top:40px;height:120px;background:#ddd}
  .ghost{display:none}
</style></head>
<body>
  <header data-uir-id="header">top</header>
  <div class="card" data-uir-id="card">card</div>
  <div class="ghost" data-uir-id="hidden">never rendered</div>
  <div data-uir-id="card">a second element claiming the same id</div>
  <div>untagged</div>
</body></html>`;

test("collect_boxes reports one box per tagged element, in document coordinates", async () => {
  const tagged = createServer((req, res) => {
    res.writeHead(200, { "content-type": "text/html" });
    res.end(TAGGED_PAGE);
  });
  await new Promise((resolve) => tagged.listen(0, "127.0.0.1", resolve));
  const url = `http://127.0.0.1:${tagged.address().port}`;
  try {
    const { code, payload } = await run({
      url,
      viewport_width: 800,
      viewport_height: 600,
      output_path: join(workdir, "boxes.png"),
      collect_boxes: true,
    });
    assert.equal(code, 0, JSON.stringify(payload));
    assert.equal(payload.box_count, 3, "three distinct ids are rendered");
    assert.deepEqual(payload.boxes.header, { x: 0, y: 0, w: 800, h: 64 });
    assert.equal(payload.boxes.card.y, 104, "64px header + 40px margin");
    assert.equal(payload.boxes.card.h, 120);
    assert.deepEqual(payload.boxes.hidden, { x: 0, y: 0, w: 0, h: 0 },
      "a display:none node is reported as a zero box, not omitted");
    assert.deepEqual(payload.duplicate_ids, ["card"],
      "the first element wins; the second one is reported instead of silently merging");
  } finally {
    tagged.close();
  }
});

test("boxes are not collected unless they are asked for", async () => {
  const { code, payload } = await run({
    url: origin,
    viewport_width: 320,
    viewport_height: 240,
    output_path: join(workdir, "no-boxes.png"),
  });
  assert.equal(code, 0, JSON.stringify(payload));
  assert.equal(payload.boxes, undefined, "a plain screenshot request stays a plain screenshot");
});
