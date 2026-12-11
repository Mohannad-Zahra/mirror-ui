"""
Tests for ISSUE-053: the render template and `stage_project()`.

Three layers:
  * the layout contract — what lands where, what is refused (no Node needed);
  * the real Vite toolchain — the staged project boots and every module compiles (skips without Vite);
  * Tailwind — a rendered `p-4 bg-red-500` really is 16px of padding on a red box, read back from
    Chromium's computed style. "It looks styled" is not evidence; this is.
"""

import asyncio
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

import pytest

from src.codegen.render_project import (APP_FILE, MANIFEST_NAME, SHELL_FILES, TEMPLATE_DIR,
                                        WORK_DIR, ProjectLayoutError, clear_generated,
                                        copy_template, plan_layout, renderable, stage_project)

TOOLS_DIR = Path(__file__).parent.parent / "tools"
RENDER = TOOLS_DIR / "vite_render.mjs"
NODE = shutil.which("node")
HAS_VITE = NODE is not None and (TOOLS_DIR / "node_modules" / "vite").exists()


def _browsers_dir() -> Path:
    override = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright"
    return Path.home() / ".cache" / "ms-playwright"


HAS_PLAYWRIGHT = (
    NODE is not None
    and (TOOLS_DIR / "node_modules" / "playwright").exists()
    and _browsers_dir().exists()
)
needs_vite = pytest.mark.skipif(not HAS_VITE, reason="Node.js and/or tools/node_modules/vite missing")
needs_browser = pytest.mark.skipif(
    not (HAS_VITE and HAS_PLAYWRIGHT),
    reason="Vite + Playwright + `npx playwright install chromium` needed")


APP_JSX = '''import Hero from "./components/Hero";

export default function App() {
  return (
    <div className="p-4 bg-red-500" data-testid="box">
      <Hero />
    </div>
  );
}
'''

HERO_JSX = '''export default function Hero() {
  return <h1 className="text-2xl">hello</h1>;
}
'''

FILES = {APP_FILE: APP_JSX, "src/components/Hero.jsx": HERO_JSX}


@pytest.fixture
def render_root():
    """A render root *inside* `tools/` — module resolution depends on it (see the module docstring).

    `tmp_path` cannot be used here: a project outside `tools/` cannot resolve `tailwindcss`.
    """
    root = TOOLS_DIR / ".pytest-render" / uuid.uuid4().hex
    yield root
    shutil.rmtree(root, ignore_errors=True)


def run(coro):
    return asyncio.run(coro)


# --- the template itself ------------------------------------------------------

def test_the_template_ships_a_complete_shell():
    for name in SHELL_FILES:
        assert (TEMPLATE_DIR / name).is_file(), f"template is missing {name}"


def test_the_template_entry_module_mounts_the_generated_app():
    main = (TEMPLATE_DIR / "src" / "main.jsx").read_text(encoding="utf-8")
    # Asserting the *text*, not the path: `"main.jsx" in str(path)` would pass on any file.
    assert "createRoot" in main
    assert 'from "./App.jsx"' in main
    assert '"./index.css"' in main


def test_the_template_stylesheet_is_the_one_tailwind_line():
    css = (TEMPLATE_DIR / "src" / "index.css").read_text(encoding="utf-8")
    assert '@import "tailwindcss"' in css
    assert "tailwind.config" not in css


def test_the_template_placeholder_app_replaces_itself_cleanly():
    """The placeholder must be valid JSX and *replaceable*: staging overwrites this exact file."""
    app = (TEMPLATE_DIR / APP_FILE).read_text(encoding="utf-8")
    assert "export default function App" in app


def test_vite_config_carries_the_react_and_tailwind_plugins():
    config = (TEMPLATE_DIR / "vite.config.js").read_text(encoding="utf-8")
    assert "react()" in config and "tailwindcss()" in config


# --- layout ------------------------------------------------------------------

def test_generated_files_land_next_to_the_shell(render_root):
    project = stage_project(FILES, render_root)
    assert project.root == render_root
    assert project.app.is_file()
    assert (render_root / "src" / "components" / "Hero.jsx").is_file()
    for name in SHELL_FILES:
        assert (render_root / name).is_file(), f"{name} did not come with the shell"


def test_the_shell_is_refreshed_from_the_template_each_stage(render_root):
    stage_project(FILES, render_root)
    (render_root / "index.html").write_text("tampered", encoding="utf-8")
    stage_project({APP_FILE: APP_JSX}, render_root)
    assert (render_root / "index.html").read_text(encoding="utf-8") == \
        (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")


def test_a_missing_app_is_refused_before_anything_is_written(render_root):
    with pytest.raises(ProjectLayoutError, match="src/App.jsx"):
        stage_project({"src/components/Hero.jsx": HERO_JSX}, render_root)
    assert not render_root.exists(), "a refused stage must not leave a half-built project"


def test_windows_separators_are_normalized(render_root):
    project = stage_project({"src\\App.jsx": APP_JSX}, render_root)
    assert "src/App.jsx" in project.relative()
    assert (render_root / "src" / "App.jsx").is_file()


@pytest.mark.parametrize("bad", ["../outside.jsx", "/etc/passwd", "C:\\Windows\\x.jsx",
                                 "src/../../x.jsx"])
def test_paths_that_escape_the_project_are_refused(bad):
    with pytest.raises(ProjectLayoutError):
        plan_layout({APP_FILE: APP_JSX, bad: HERO_JSX})


def test_an_empty_file_is_refused():
    with pytest.raises(ProjectLayoutError, match="empty"):
        plan_layout({APP_FILE: "   \n"})


def test_two_paths_cannot_collide():
    with pytest.raises(ProjectLayoutError, match="same path"):
        plan_layout({APP_FILE: APP_JSX, "./src/App.jsx": HERO_JSX})


@pytest.mark.parametrize("shell_file", SHELL_FILES)
def test_generated_code_cannot_overwrite_the_shell(shell_file):
    """`main.jsx` and `index.css` are ours: letting the model write them breaks the page."""
    with pytest.raises(ProjectLayoutError, match="render shell|outside src/"):
        plan_layout({APP_FILE: APP_JSX, shell_file: "// nope"})


@pytest.mark.parametrize("path", [
    "SRC/main.jsx",              # Windows/macOS: same file as the shell
    "src/MAIN.jsx",
    "postcss.config.js",         # Vite/Tailwind would run it
    "tailwind.config.js",
    "vite.config.ts",            # Vite would load it instead of vite.config.js
    ".mirror-ui-generated.json",  # our own manifest
    "index.html",
])
def test_only_files_under_src_are_accepted(path):
    """Everything outside `src/` is either ours or read by the toolchain itself.

    Measured before this rule existed: all seven of these were accepted, `vite.config.ts` would
    have been loaded by Vite in preference to the shell config, and `SRC/main.jsx` overwrote the
    entry module on any case-insensitive filesystem.
    """
    with pytest.raises(ProjectLayoutError):
        plan_layout({APP_FILE: APP_JSX, path: "anything"})


def test_generated_files_may_nest_under_src():
    planned = plan_layout({APP_FILE: APP_JSX, "src/components/ui/Card.jsx": HERO_JSX,
                           "src/hooks/useThing.js": "export const x = 1;\n"})
    assert "src/components/ui/Card.jsx" in planned


def test_an_incomplete_template_fails_loudly(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html>", encoding="utf-8")
    with pytest.raises(ProjectLayoutError, match="template incomplete"):
        copy_template(tmp_path, template=tmp_path)


def test_a_render_root_outside_tools_is_refused(tmp_path):
    """Measured trap: outside `tools/`, `@vitejs/plugin-react` does not resolve and the page
    renders *unstyled* rather than failing. Refusing is the only safe answer."""
    with pytest.raises(ProjectLayoutError, match="outside"):
        stage_project(FILES, tmp_path / "app")


# --- iteration hygiene --------------------------------------------------------

def test_a_second_stage_drops_the_component_the_first_one_wrote(render_root):
    stage_project(FILES, render_root)
    assert (render_root / "src" / "components" / "Hero.jsx").is_file()
    project = stage_project({APP_FILE: APP_JSX}, render_root)      # a later attempt drops Hero
    assert not (render_root / "src" / "components").exists()
    assert project.cleared == ["src/App.jsx", "src/components/Hero.jsx"]
    assert (render_root / APP_FILE).is_file(), "the App must be rewritten, not removed"


def test_clearing_never_removes_a_shell_file(render_root):
    project = stage_project(FILES, render_root)
    removed = clear_generated(project.root)
    for name in SHELL_FILES:
        assert name not in removed
        assert (render_root / name).is_file()


def test_the_manifest_records_what_was_written(render_root):
    stage_project(FILES, render_root)
    manifest = json.loads((render_root / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["files"] == ["src/App.jsx", "src/components/Hero.jsx"]


def test_the_archive_keeps_a_copy_of_the_iteration(render_root, tmp_path):
    """ISSUE-041 needs the source of iteration N after iteration N+1 has overwritten the root."""
    archive = tmp_path / "artifacts" / "iter-1"
    stage_project(FILES, render_root, archive=archive)
    stage_project({APP_FILE: APP_JSX}, render_root)
    assert (archive / "src" / "components" / "Hero.jsx").is_file()


def test_line_endings_survive_the_copy(render_root):
    crlf = 'const a = 1;\r\nconst b = 2;\r\n'
    project = stage_project({APP_FILE: crlf}, render_root)
    assert project.app.read_bytes() == crlf.encode("utf-8")


def test_renderable_is_a_cheap_precheck():
    assert renderable(FILES)
    assert not renderable({"src/components/Hero.jsx": HERO_JSX})
    assert not renderable({})


# --- the real toolchain ------------------------------------------------------

async def _start_render(project_dir, timeout=120.0):
    """Start `vite_render.mjs` with stdin *left open* — closing it is the stop signal."""
    proc = await asyncio.create_subprocess_exec(
        NODE, str(RENDER), cwd=str(TOOLS_DIR),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    proc.stdin.write(json.dumps({"project_dir": str(project_dir)}).encode() + b"\n")
    await proc.stdin.drain()
    line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
    assert line, "vite_render printed nothing"
    return json.loads(line), proc


async def _stop(proc):
    if proc.returncode is None:
        try:
            proc.stdin.close()
        except Exception:                                     # pragma: no cover - already closed
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=15)
        except asyncio.TimeoutError:                          # pragma: no cover - defensive
            proc.kill()
            await proc.wait()


async def _computed_style(url, selector):
    """Ask Chromium what the element actually looks like — the only honest Tailwind assertion."""
    script = f"""
    const {{ chromium }} = require("playwright");
    (async () => {{
      const browser = await chromium.launch({{ args: ["--no-sandbox", "--disable-dev-shm-usage"] }});
      const page = await browser.newPage({{ viewport: {{ width: 800, height: 600 }} }});
      await page.goto({json.dumps(url)}, {{ waitUntil: "networkidle", timeout: 30000 }});
      const result = await page.evaluate((sel) => {{
        const el = document.querySelector(sel);
        if (!el) return {{ missing: true }};
        const style = getComputedStyle(el);
        // Tailwind v4 tokens are OKLCH; the canvas is the only engine-accurate way to read the
        // colour as 8-bit sRGB without re-implementing the conversion here.
        const canvas = document.createElement("canvas").getContext("2d");
        canvas.fillStyle = style.backgroundColor;
        canvas.fillRect(0, 0, 1, 1);
        const pixel = Array.from(canvas.getImageData(0, 0, 1, 1).data);
        const heading = document.querySelector("h1");
        return {{ padding: style.paddingTop, background: style.backgroundColor, pixel,
                 fontSize: heading ? getComputedStyle(heading).fontSize : null,
                 letterSpacing: style.letterSpacing,
                 rect: el.getBoundingClientRect().toJSON() }};
      }}, {json.dumps(selector)});
      await browser.close();
      process.stdout.write(JSON.stringify(result));
    }})().catch((err) => {{ process.stderr.write(String(err)); process.exit(1); }});
    """
    proc = await asyncio.create_subprocess_exec(
        NODE, "-e", script, cwd=str(TOOLS_DIR),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(proc.communicate(), timeout=180)
    assert proc.returncode == 0, err.decode()[-800:]
    return json.loads(out)


@needs_vite
def test_a_staged_project_compiles_and_boots(render_root):
    project = stage_project(FILES, render_root)

    async def scenario():
        payload, proc = await _start_render(project.root)
        try:
            assert "error" not in payload, payload
            assert payload["modules"] >= 2
        finally:
            await _stop(proc)

    run(scenario())


@needs_browser
def test_tailwind_really_compiles_in_the_staged_project(render_root):
    """`p-4 bg-red-500` must reach the browser as 16px padding and a red background.

    Without Tailwind wired into the toolchain the page still renders — it is just unstyled, and
    every visual score downstream is meaningless. So this asserts computed style, not markup.
    """
    project = stage_project(FILES, render_root)

    async def scenario():
        payload, proc = await _start_render(project.root)
        try:
            assert "error" not in payload, payload
            return await _computed_style(payload["url"] + "/", "[data-testid=box]")
        finally:
            await _stop(proc)

    style = run(scenario())
    assert not style.get("missing"), "the generated App.jsx did not render"
    assert style["padding"] == "16px", f"p-4 did not compile, got {style['padding']}"
    assert style["fontSize"] == "24px", f"text-2xl did not compile, got {style['fontSize']}"
    # Measured: Tailwind v4's red-500 is oklch(63.7% 0.237 25.331) -> rgb(251, 44, 54); v3's was
    # rgb(239, 68, 68). The assertion is "the box is opaque red", not a palette revision.
    red, green, blue, alpha = style["pixel"]
    assert alpha == 255 and red > 200 and green < 100 and blue < 100, style["background"]
    assert style["rect"]["width"] > 0 and style["rect"]["height"] > 0


@needs_browser
def test_tailwind_scans_the_gitignored_production_root():
    """The production root (`tools/.render`) is in `tools/.gitignore`, and Tailwind skips ignored
    paths when it collects class names. If it skipped this one, generated components would render
    unstyled — the exact silent failure ISSUE-053 exists to prevent — so this stages into the real
    root and asserts a class that appears **only** in a generated component.
    """
    app = ('.import Hero from "./components/Hero";\n'
           'export default function App() {\n'
           '  return <div className="p-4" data-testid="box"><Hero /></div>;\n'
           '}\n').lstrip(".")
    hero = ('export default function Hero() {\n'
            '  return <h1 className="tracking-[3px]" data-testid="hero">hello</h1>;\n'
            '}\n')
    project = stage_project({"src/App.jsx": app, "src/components/Hero.jsx": hero}, WORK_DIR)

    async def scenario():
        payload, proc = await _start_render(project.root)
        try:
            assert "error" not in payload, payload
            return await _computed_style(payload["url"] + "/", "[data-testid=hero]")
        finally:
            await _stop(proc)

    try:
        style = run(scenario())
        assert not style.get("missing"), "the generated component did not render"
        assert style["letterSpacing"] == "3px", (
            f"Tailwind skipped the generated component (letter-spacing {style['letterSpacing']})")
    finally:
        clear_generated(WORK_DIR)
        shutil.rmtree(WORK_DIR, ignore_errors=True)
