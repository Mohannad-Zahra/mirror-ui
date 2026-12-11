#!/usr/bin/env node
// ISSUE-038 (GitHub #39): boot a Vite dev server for the render template and hand back its URL.
//
// Contract (one JSON object in, one JSON line out):
//   stdin : {"project_dir": "...", "timeout_ms": 60000, "port": 5173}
//   stdout: {"url": "http://127.0.0.1:5173/", "port": 5173, "modules": 3, "boot_ms": 412}
//           -> the server is up and the project compiles; this process stays alive
//           {"error": "...", "stderr": "..."}   -> exit 1, nothing is left running
//   exit  : 0 running (until stdin closes) / 1 cannot serve / 2 bad request
//
// Vite runs *in this process* (`createServer`), not as a spawned `npx vite`. That is what makes
// criterion 3 cheap: the server's lifetime is this process's lifetime, so there is no process
// group to kill and nothing to leak. The caller keeps stdin open while it works and closes it to
// say "done" — a Python process that crashes also closes the pipe, so the server cannot outlive it.
//
// And a dev server that boots is not a project that compiles. Vite answers `/` with 200 even when
// a component cannot be transformed, so the boot is followed by a transform of *every* module
// (Vite compiles lazily, per request, and this is the request). Without it the caller screenshots
// a blank page and the correction loop blames components that were never broken.
import { existsSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_TIMEOUT_MS = 60_000;
const DEFAULT_PORT = 5173;
const SKIP_DIRS = new Set(["node_modules", ".git", "dist", "build", ".vite"]);
const MODULE_EXT = new Set([".jsx", ".tsx", ".js", ".css"]);

const startedAt = Date.now();
const originalPpid = process.ppid;

let server = null;
let stderrTail = "";
let shuttingDown = false;
let serving = false;

function note(text) {
  stderrTail = (stderrTail + String(text)).slice(-4000);
}

function output(payload) {
  process.stdout.write(`${JSON.stringify(payload)}\n`);
}

async function shutdown(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  try {
    if (server) await server.close();
  } catch (err) {
    note(`close failed: ${err.message}`);
  }
  process.exit(code);
}

function fail(error, extra = {}) {
  output({ error: String(error), stderr: stderrTail.trim(), ...extra });
  return shutdown(1);
}

// Every module in `src/`, as a URL path Vite can transform. Vite compiles lazily, so this list is
// the whole compile check: no request, no compilation, no error.
//
// Only `src/`: that is what the fan-out writes. `vite.config.js` sits next to it and is Node code
// — pushing it through the browser pipeline means compiling `@vitejs/plugin-react` and Babel as if
// a browser had asked for them. It happens to work today, and it is exactly the kind of coupling
// that turns a plugin upgrade into "every render fails" with an error that has nothing to do with
// the generated code.
function collectModules(root) {
  const found = [];
  const walk = (dir) => {
    let entries;
    try {
      entries = readdirSync(dir);
    } catch {
      return;
    }
    for (const name of entries) {
      if (SKIP_DIRS.has(name)) continue;
      const full = path.join(dir, name);
      let stat;
      try {
        stat = statSync(full);
      } catch {
        continue;
      }
      if (stat.isDirectory()) walk(full);
      else if (MODULE_EXT.has(path.extname(name))) {
        found.push(`/${path.relative(root, full).split(path.sep).join("/")}`);
      }
    }
  };
  walk(path.join(root, "src"));
  return found.sort();
}

// One line of request, then keep stdin open: `end` is the caller's stop signal.
function readRequest() {
  return new Promise((resolve, reject) => {
    const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
    let settled = false;
    rl.on("line", (line) => {
      if (settled || !line.trim()) return;
      settled = true;
      resolve(line);
    });
    rl.on("close", () => {
      if (!settled) {
        reject(new Error("stdin closed before a request was read"));
        return;
      }
      // EOF after a request only stops the server once we are actually serving; before that the
      // exit code belongs to whoever is still deciding the request (measured: an invalid request
      // on a closed pipe exited 0 instead of 2 because this handler won the race).
      if (serving) shutdown(0);
    });
    rl.on("error", (err) => {
      if (!settled) reject(err);
    });
  });
}

function reportTransformError(modulePath, err) {
  const first = String(err.message || err).split("\n").filter(Boolean)[0] || "transform failed";
  const where = err.loc ? ` (${modulePath}:${err.loc.line}:${err.loc.column})` : "";
  return `${modulePath} does not compile: ${first}${where}`;
}

async function main() {
  let request;
  try {
    request = JSON.parse(await readRequest());
  } catch (err) {
    output({ error: `invalid request on stdin: ${err.message}`, stderr: "" });
    return shutdown(2);
  }

  const projectDir = request.project_dir ?? request.projectDir;
  if (!projectDir) {
    output({ error: "project_dir is required", stderr: "" });
    return shutdown(2);
  }
  const root = path.resolve(projectDir);
  if (!existsSync(root) || !statSync(root).isDirectory()) {
    return fail(`project_dir does not exist: ${root}`);
  }
  if (!existsSync(path.join(root, "index.html"))) {
    return fail(`no index.html in ${root} — that is not a Vite project`);
  }

  const timeoutMs = Number(request.timeout_ms ?? request.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  const requestedPort = Number(request.port ?? DEFAULT_PORT) || DEFAULT_PORT;

  let createServer;
  try {
    ({ createServer } = await import("vite"));
  } catch {
    return fail(`vite is not installed in ${HERE} (run: cd tools && npm install)`);
  }

  const configFile = request.config_file
    ? path.resolve(request.config_file)
    : path.join(root, "vite.config.js");

  const bootTimer = setTimeout(() => {
    fail(`the server did not answer within ${timeoutMs}ms`);
  }, timeoutMs);
  bootTimer.unref();

  try {
    server = await createServer({
      root,
      // The dependency cache stays per root (Vite's default). Sharing one cache across render
      // roots looked like an obvious saving, but measured: with a shared cache Vite re-optimizes
      // late in roughly one boot in eight and pushes a full reload to the page — a screenshot
      // taken at that moment catches a destroyed context, or a blank frame.
      configFile: existsSync(configFile) ? configFile : undefined,
      logLevel: "silent",
      // strictPort:false -> the next free port instead of a crash when 5173 is taken.
      server: { host: "127.0.0.1", port: requestedPort, strictPort: false },
    });
    await server.listen();
  } catch (err) {
    clearTimeout(bootTimer);
    return fail(`vite could not start: ${err.message || err}`);
  }

  const url = server.resolvedUrls?.local?.[0] ?? `http://127.0.0.1:${requestedPort}/`;
  const port = Number(new URL(url).port) || requestedPort;

  const modules = collectModules(root);
  for (const modulePath of modules) {
    try {
      await server.transformRequest(modulePath);
    } catch (err) {
      return fail(reportTransformError(modulePath, err), { module: modulePath });
    }
  }

  // Let the dependency optimizer finish before handing out the URL. A browser that connects while
  // it is still running gets "504 Outdated Optimize Dep" and renders nothing.
  for (const modulePath of modules) {
    try {
      await server.warmupRequest(modulePath);
    } catch (err) {
      return fail(reportTransformError(modulePath, err), { module: modulePath });
    }
  }

  // The compile check above runs before the optimizer has settled, so those transforms were
  // memoized with a `?v=` hash that is already stale. Measured: without this line the page loads
  // /src/main.jsx from the graph, every dependency request 504s, and React never mounts — a blank
  // page produced by the very check meant to prevent blank pages. One invalidation costs a
  // re-transform of a handful of files and makes the first real request correct.
  server.moduleGraph.invalidateAll();

  clearTimeout(bootTimer);            // a hanging transform had no timeout of its own until here
  serving = true;
  output({ url, port, modules: modules.length, boot_ms: Date.now() - startedAt });

  // Fallbacks for a caller that dies without closing stdin (SIGKILL) or sends a signal.
  process.on("SIGTERM", () => shutdown(0));
  process.on("SIGINT", () => shutdown(0));
  setInterval(() => {
    if (process.ppid !== originalPpid) shutdown(0);
  }, 1000).unref();
}

process.on("uncaughtException", (err) => {
  fail(`unexpected error: ${err.stack || err.message || err}`);
});
process.on("unhandledRejection", (err) => {
  fail(`unexpected rejection: ${err?.stack || err}`);
});

main();
