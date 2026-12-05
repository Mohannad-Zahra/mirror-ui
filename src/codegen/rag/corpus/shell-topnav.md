---
id: shell-topnav
level: page_shell
component_type: container
layout_direction: column
parent_id: 
description: page shell with top navigation bar, main content and footer stacked vertically
---

```jsx
export default function App() {
  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b bg-white px-6 py-4">{/* Header */}</header>
      <main className="flex-1 px-6 py-8">{/* Content */}</main>
      <footer className="border-t bg-gray-50 px-6 py-6">{/* Footer */}</footer>
    </div>
  );
}
```
