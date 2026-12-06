---
id: comp-tab
level: component
component_type: tab
layout_direction: row
parent_id: 
description: tab bar with the active tab underlined
---

```jsx
<div className="flex border-b">{tabs.map((t) => <button key={t} className={`px-4 py-2 ${t === active ? "border-b-2 border-blue-600 text-blue-600" : "text-gray-500"}`}>{t}</button>)}</div>
```
