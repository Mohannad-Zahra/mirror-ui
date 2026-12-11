// The render config, and the only Vite config in the repo.
//
// Tailwind v4 needs no tailwind.config.js and no PostCSS file: one plugin, and `@import
// "tailwindcss"` in src/index.css is enough. Generated code may use arbitrary values like
// `bg-[#2563eb]` — those compile with no extra setup.
//
// Dependencies resolve from `tools/node_modules` (this directory is a workspace member), so a
// render never runs `npm install` and never copies a node_modules tree.
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default {
  plugins: [react(), tailwindcss()],
  server: { host: "127.0.0.1", port: 5173 },
  // The generated app's dependency set is known and small, so it is declared instead of
  // discovered. Discovery happens while the page is already loading, and a dependency found late
  // forces a re-optimization: the in-flight requests then die with "504 Outdated Optimize Dep"
  // and the page renders blank — the exact failure a screenshot pipeline cannot diagnose.
  optimizeDeps: {
    noDiscovery: true,
    include: ["react", "react-dom", "react-dom/client", "react/jsx-runtime", "react/jsx-dev-runtime"],
  },
};
