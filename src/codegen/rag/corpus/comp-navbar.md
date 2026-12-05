---
id: comp-navbar
level: component
component_type: navbar
layout_direction: row
parent_id: 
description: horizontal navigation bar with logo and row of links
---

```jsx
export default function NavBar({ links }) {
  return (
    <nav className="flex items-center justify-between bg-white px-6 py-3 shadow-sm">
      <span className="font-bold">Logo</span>
      <ul className="flex gap-6">{links.map((l) => <li key={l}><a href="#" className="text-gray-600 hover:text-gray-900">{l}</a></li>)}</ul>
    </nav>
  );
}
```
