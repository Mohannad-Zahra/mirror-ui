---
id: comp-list-item
level: component
component_type: container
layout_direction: row
parent_id: section-list
description: list item with a leading icon, title text and secondary description text
---

```jsx
export default function ListItem({ title, description }) {
  return (
    <li className="flex items-center gap-3 px-4 py-3">
      <svg className="h-5 w-5 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" />
      <div>
        <p className="font-medium">{title}</p>
        <p className="text-sm text-gray-500">{description}</p>
      </div>
    </li>
  );
}
```
