---
id: shell-landing
level: page_shell
component_type: container
layout_direction: column
parent_id: 
description: landing page shell with header, stacked full width sections and footer
---

```jsx
export default function App() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 bg-white shadow-sm" />
      <section className="py-24" />
      <section className="bg-gray-50 py-16" />
      <footer className="bg-gray-900 py-12 text-gray-300" />
    </div>
  );
}
```
