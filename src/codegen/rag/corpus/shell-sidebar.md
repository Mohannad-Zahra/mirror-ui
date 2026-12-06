---
id: shell-sidebar
level: page_shell
component_type: container
layout_direction: row
parent_id: 
description: page shell with fixed left sidebar and scrollable main content area
---

```jsx
export default function App() {
  return (
    <div className="flex min-h-screen bg-gray-50">
      <aside className="w-64 shrink-0 border-r bg-white p-4">{/* Sidebar */}</aside>
      <main className="flex-1 overflow-y-auto p-8">{/* Content */}</main>
    </div>
  );
}
```
