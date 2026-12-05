---
id: section-list
level: section
component_type: list
layout_direction: column
parent_id: 
description: vertical list of items separated by dividers
---

```jsx
export default function ItemList({ items }) {
  return (
    <ul className="divide-y rounded-lg border bg-white">
      {items.map((it) => <li key={it} className="px-4 py-3">{it}</li>)}
    </ul>
  );
}
```
