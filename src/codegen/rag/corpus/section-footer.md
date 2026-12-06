---
id: section-footer
level: section
component_type: footer
layout_direction: grid
parent_id: 
description: footer with multiple link columns and copyright line at the bottom
---

```jsx
export default function Footer({ columns }) {
  return (
    <footer className="bg-gray-900 px-6 py-12 text-gray-300">
      <div className="mx-auto grid max-w-6xl grid-cols-2 gap-8 md:grid-cols-4">
        {columns.map((c) => (
          <ul key={c.title} className="space-y-2">
            <li className="font-semibold text-white">{c.title}</li>
            {c.links.map((l) => <li key={l}><a href="#">{l}</a></li>)}
          </ul>
        ))}
      </div>
      <p className="mt-8 text-center text-sm">2025 All rights reserved</p>
    </footer>
  );
}
```
