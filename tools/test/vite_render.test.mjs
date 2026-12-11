// Tests for vite_render.mjs (ISSUE-038 / GitHub #39).
// Run from tools/:  npm install && npm test
//
// Every project here is a copy of `react_template` placed under `tools/`: that is the only place
// a render root can resolve `@vitejs/plugin-react` and `tailwindcss` (see the note in
// src/codegen/render_project.py — outside `tools/` the page renders unstyled instead of failing).
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const TOOLS = join(dirname(fileURLToPath(import.meta.url)), "..");
const SCRIPT = join(TOOLS, "vite_render.mjs");
const TEMPLATE = join(TOOLS, "react_template");
const SCRATCH = join(TOOLS, ".test-tmp");

const APP_OK = `export default function App() {
  return <div className="p-4" data-testid="box">hello</div>;
}
`;

// A file the syntax gate would already have rejected: the point is that the renderer refuses to
// hand out a URL to a caller who would then screenshot a blank page.
const APP_BROKEN = `export default function App() {
  return <div><p>hello</div>;
}
`;

const APP_MISSING_IMPORT = `import Nope from "./components/Nope.jsx";

export default function App() {
  return <Nope />;
}
`;

mkdirSync(SCRATCH, { recursive: true });

/** A render root under `tools/`: the template shell plus the given generated files. */
function project(files, { keep = false } = {}) {
  const root = mkdtempSync(join(SCRATCH, "proj-"));
  cpSync(TEMPLATE, root, {
    recursive: true,
    filter: (src) => !src.includes("node_modules"),
  });
  for (const [name, source] of Object.entries(files)) {
    const target = join(root, name);
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, source);
  }
  if (!keep) process.on("exit", () => rmSync(root, { recursive: true, force: true }));
  return root;
}

// Starts the tool and resolves with the first JSON line plus the child. stdin is deliberately left
// OPEN: closing it is the tool's stop signal, so `stop()` is what shuts the server down.
function start(request, { waitMs = 90_000 } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [SCRIPT], { stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`no JSON after ${waitMs}ms; stderr=${stderr.slice(-500)}`));
    }, waitMs);

    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
      const newline = stdout.indexOf("\n");
      if (newline === -1) return;
      clearTimeout(timer);
      resolve({ payload: JSON.parse(stdout.slice(0, newline)), child, stderr: () => stderr });
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`exited ${code} before printing a line; stderr=${stderr.slice(-500)}`));
    });
    child.stdin.write(JSON.stringify(request) + "\n");
  });
}

/** Start the tool and wait for it to exit on its own (failure cases). */
function runToExit(request) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [SCRIPT], { stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stdin.write(JSON.stringify(request) + "\n");
    child.on("exit", (code) => {
      const line = stdout.split("\n").find((l) => l.trim());
      resolve({ code, payload: line ? JSON.parse(line) : {} });
    });
  });
}

function stop(child) {
  return new Promise((resolve) => {
    if (child.exitCode !== null) return resolve(child.exitCode);
    child.on("exit", (resolveCode) => resolve(resolveCode));
    child.stdin.end(); // the contract: stdin closing is what stops the server
  });
}

async function httpStatus(url) {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(5000) });
    return res.status;
  } catch {
    return 0;
  }
}

async function waitUntilGone(url, tries = 40) {
  let status = await httpStatus(url);
  for (let i = 0; i < tries && status !== 0; i++) {
    await new Promise((r) => setTimeout(r, 150));
    status = await httpStatus(url);
  }
  return status;
}

// --- the template ------------------------------------------------------------

test("the template is a project Vite can serve", () => {
  for (const name of ["index.html", "package.json", "vite.config.js", "src/main.jsx",
    "src/index.css", "src/App.jsx"]) {
    readFileSync(join(TEMPLATE, name), "utf8"); // throws if the shell lost a file
  }
  const pkg = JSON.parse(readFileSync(join(TEMPLATE, "package.json"), "utf8"));
  assert.equal(pkg.type, "module", "vite.config.js is ESM and needs type:module next to it");
  const config = readFileSync(join(TEMPLATE, "vite.config.js"), "utf8");
  assert.match(config, /react\(\)/);
  assert.match(config, /tailwindcss\(\)/);
});

// --- the contract ------------------------------------------------------------

test("a valid project returns a reachable url", async () => {
  const root = project({ "src/App.jsx": APP_OK });
  const { payload, child } = await start({ project_dir: root });
  try {
    assert.match(payload.url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
    assert.ok(payload.port > 0);
    assert.equal(await httpStatus(`${payload.url}`), 200);
    assert.equal(await httpStatus(`${payload.url}src/App.jsx`), 200);
    // Exactly the three files in `src/` — and not `vite.config.js`, which is Node code and is
    // deliberately never pushed through the browser pipeline (see collectModules).
    assert.equal(payload.modules, 3, `expected src/ only, got ${payload.modules}`);
    assert.ok(payload.boot_ms > 0 && payload.boot_ms < 30_000, `boot_ms=${payload.boot_ms}`);
  } finally {
    await stop(child);
  }
});

test("the generated project needs no node_modules of its own", async () => {
  // React and the JSX transform come from tools/node_modules: nothing is installed in `root`.
  const root = project({ "src/App.jsx": APP_OK });
  const { payload, child } = await start({ project_dir: root });
  try {
    assert.equal(await httpStatus(`${payload.url}src/main.jsx`), 200);
    assert.doesNotMatch(readFileSync(join(root, "src", "main.jsx"), "utf8"), /vite/, "the shell is ours");
  } finally {
    await stop(child);
  }
});

test("a dependency url in a served module really answers", async () => {
  // Regression, measured: the compile check transforms modules before Vite's dependency optimizer
  // has settled, so those transforms were memoized with a stale `?v=` hash. The page then loaded,
  // every dependency request returned "504 Outdated Optimize Dep", and React never mounted — a
  // blank page produced by the check meant to prevent blank pages. The fix is one invalidation
  // after the check; this test is what notices if it goes away.
  const root = project({ "src/App.jsx": APP_OK });
  const { payload, child } = await start({ project_dir: root });
  try {
    const source = await (await fetch(`${payload.url}src/main.jsx`)).text();
    const deps = [...source.matchAll(/from\s+"([^"]+\.js\?v=[0-9a-f]+)"/g)].map((m) => m[1]);
    assert.ok(deps.length > 0, "main.jsx should import pre-bundled dependencies");
    for (const dep of deps) {
      const status = await httpStatus(`${payload.url}${dep.replace(/^\//, "")}`);
      assert.equal(status, 200, `${dep} answered ${status} (stale optimize hash)`);
    }
  } finally {
    await stop(child);
  }
});

// --- refusing to be a lie ----------------------------------------------------

test("a compile error is reported instead of a url, exit code 1", async () => {
  const root = project({ "src/App.jsx": APP_BROKEN });
  const { code, payload } = await runToExit({ project_dir: root });
  assert.equal(code, 1);
  assert.match(payload.error, /src\/App\.jsx does not compile/);
  assert.equal(payload.url, undefined);
  assert.equal(payload.module, "/src/App.jsx");
});

test("a missing component import is a compile error, not a blank page", async () => {
  const root = project({ "src/App.jsx": APP_MISSING_IMPORT });
  const { code, payload } = await runToExit({ project_dir: root });
  assert.equal(code, 1);
  assert.match(payload.error, /Nope/);
});

test("a stylesheet that cannot resolve is a compile error", async () => {
  // The original failure this tool exists for: an unresolvable `@import` boots fine and renders
  // an unstyled page, which every visual metric downstream then scores as a design failure.
  const root = project({ "src/App.jsx": APP_OK, "src/index.css": '@import "no-such-package";\n' });
  const { code, payload } = await runToExit({ project_dir: root });
  assert.equal(code, 1);
  assert.match(payload.error, /index\.css does not compile/);
});

test("a project without index.html is rejected before vite starts", async () => {
  const root = project({ "src/App.jsx": APP_OK });
  rmSync(join(root, "index.html"));
  const { code, payload } = await runToExit({ project_dir: root });
  assert.equal(code, 1);
  assert.match(payload.error, /index\.html/);
});

test("a missing project_dir is rejected", async () => {
  const { code, payload } = await runToExit({ project_dir: join(TOOLS, "does-not-exist-at-all") });
  assert.equal(code, 1);
  assert.match(payload.error, /does not exist/);
});

test("invalid stdin is exit code 2, not a crash", async () => {
  const child = spawn(process.execPath, [SCRIPT], { stdio: ["pipe", "pipe", "pipe"] });
  let stdout = "";
  child.stdout.on("data", (chunk) => {
    stdout += chunk;
  });
  const code = await new Promise((resolve) => {
    child.on("exit", resolve);
    child.stdin.end("this is not json");
  });
  assert.equal(code, 2);
  assert.match(JSON.parse(stdout).error, /invalid request/);
});

test("a request without project_dir is exit code 2", async () => {
  const { code, payload } = await runToExit({});
  assert.equal(code, 2);
  assert.match(payload.error, /project_dir is required/);
});

// --- criterion 3: nothing is left running ------------------------------------

test("closing stdin stops the dev server", async () => {
  const root = project({ "src/App.jsx": APP_OK });
  const { payload, child } = await start({ project_dir: root });
  assert.equal(await httpStatus(payload.url), 200);
  const code = await stop(child);
  assert.equal(code, 0, "a clean shutdown is exit code 0");
  assert.equal(await waitUntilGone(payload.url), 0, "the port still answers after the tool exited");
});

test("SIGTERM stops the dev server it started", async () => {
  const root = project({ "src/App.jsx": APP_OK });
  const { payload, child } = await start({ project_dir: root });
  assert.equal(await httpStatus(payload.url), 200);
  child.kill("SIGTERM");
  await new Promise((resolve) => child.on("exit", resolve));
  assert.equal(await waitUntilGone(payload.url), 0, "the server still answers after SIGTERM");
});

test("the tool exits when its parent disappears, and takes vite with it", async (t) => {
  // An orchestrator that dies without a signal must not leave a dev server behind.
  //
  // The child's stdin is the *test* process's pipe, not the wrapper's: if the wrapper held it, its
  // exit would close stdin, the stdin handler would stop the tool, and the ppid watch would never
  // be exercised. With the pipe held elsewhere, only the ppid watch can stop it.
  // Node's `process.ppid` does not change on Windows, so there the watch cannot fire and stdin
  // remains the mechanism — skip rather than assert a Unix-only behaviour.
  if (process.platform === "win32") return t.skip("process.ppid never changes on Windows");

  const root = project({ "src/App.jsx": APP_OK });
  const wrapper = `
    const { spawn } = require("node:child_process");
    const child = spawn(process.execPath, [process.env.SCRIPT], { stdio: ["inherit", "pipe", "inherit"] });
    child.stdout.once("data", (chunk) => {
      process.stdout.write(chunk.toString().split("\\n")[0] + "\\n");
      // Stay briefly so the test can see the server working, then die without a signal — the
      // parent is gone and nobody will tell the tool to stop.
      setTimeout(() => process.exit(0), 2500);
    });
  `;
  const proxy = spawn(process.execPath, ["-e", wrapper], {
    stdio: ["pipe", "pipe", "ignore"],
    env: { ...process.env, SCRIPT, ROOT: root },
  });
  const payload = await new Promise((resolve, reject) => {
    let out = "";
    proxy.stdout.on("data", (chunk) => {
      out += chunk;
      const newline = out.indexOf("\n");
      if (newline !== -1) resolve(JSON.parse(out.slice(0, newline)));
    });
    proxy.on("exit", () => reject(new Error("the wrapper exited without a url")));
    // The request goes through the inherited pipe, which stays open for the whole test.
    proxy.stdin.write(JSON.stringify({ project_dir: root }) + "\n");
  });

  assert.equal(await httpStatus(payload.url), 200, "the server answered while the tool was alive");

  // The orphaned tool keeps stdin open, so only the ppid watch can stop it.
  let status = 200;
  for (let i = 0; i < 40 && status !== 0; i++) {
    await new Promise((r) => setTimeout(r, 150));
    status = await httpStatus(payload.url);
  }
  proxy.stdin.end();
  assert.equal(status, 0, "an orphaned render server is still answering");
});
