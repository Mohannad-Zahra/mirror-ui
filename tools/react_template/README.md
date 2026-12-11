# Render template (ISSUE-053)

The React project that generated code is rendered *inside*. It is never edited by hand during a
render, never published, and never installed per attempt.

```
index.html          <div id="root"></div> + <script type="module" src="/src/main.jsx">
package.json        "type": "module" + the dependencies (installed once at ../)
vite.config.js      plugins: [react(), tailwindcss()]
src/main.jsx        createRoot(...).render(<App />), imports ./index.css
src/index.css       @import "tailwindcss";
src/App.jsx         placeholder — generated code replaces it
```

## How it is used

`src/codegen/render_project.py::stage_project(files)` copies the shell into `tools/.render`
(gitignored) and writes one iteration's generated files there. `tools/vite_render.mjs` serves
`tools/.render`; `tools/playwright_shoot.mjs` photographs it.

Editing a file here changes what every render looks like. The placeholder `App.jsx` exists only so
the template itself is a working project — open it with `npm run dev` and you should see a styled
page, not a blank one.

## Two constraints that are easy to lose

1. **The render root must live under `tools/`.** `@vitejs/plugin-react` and `tailwindcss` resolve by
   walking up to `tools/node_modules`. Measured: the same project at `/tmp/x` fails with
   `Cannot find package '@vitejs/plugin-react'`, and a root *inside* `tools/` but without a plugin
   config renders an **unstyled** page instead of failing. `stage_project()` refuses a root outside
   `tools/`.
2. **`package.json` is part of the shell.** It carries `"type": "module"`; without it Vite loads
   `vite.config.js` as CommonJS and the config dies on its own `import` statements.

## Tailwind

v4 needs no `tailwind.config.js` and no PostCSS file — one plugin, one `@import`. Arbitrary values
(`bg-[#2563eb]`) work as-is. The dependency list in `optimizeDeps` is declared rather than
discovered: a dependency discovered while the page is loading triggers a re-optimization and the
in-flight requests fail with `504 (Outdated Optimize Dep)`, which looks exactly like a broken page.
