---
id: section-sidebar-nav
level: section
component_type: sidebar
layout_direction: column
parent_id: 
description: vertical sidebar navigation with a list of links and the active item highlighted
---

```jsx
export default function Sidebar({ links, active }) {
  return (
    <aside className="w-64 border-r bg-white p-4">
      <ul className="flex flex-col gap-1">
        {links.map((l) => (
          <li key={l}>
            <a href="#" className={`block rounded-lg px-3 py-2 ${l === active ? "bg-blue-50 text-blue-700" : "text-gray-600 hover:bg-gray-100"}`}>{l}</a>
          </li>
        ))}
      </ul>
    </aside>
  );
}
```
