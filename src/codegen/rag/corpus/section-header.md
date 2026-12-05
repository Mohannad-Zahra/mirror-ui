---
id: section-header
level: section
component_type: header
layout_direction: row
parent_id: 
description: page header with logo on the left, navigation links and call to action button on the right
---

```jsx
export default function Header({ links }) {
  return (
    <header className="flex items-center justify-between border-b bg-white px-6 py-4">
      <span className="text-xl font-bold">Logo</span>
      <nav className="flex items-center gap-6">
        {links.map((l) => <a key={l} href="#" className="text-gray-600 hover:text-gray-900">{l}</a>)}
        <button className="rounded-lg bg-blue-600 px-4 py-2 text-white">Sign up</button>
      </nav>
    </header>
  );
}
```
