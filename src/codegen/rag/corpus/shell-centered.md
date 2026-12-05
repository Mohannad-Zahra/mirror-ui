---
id: shell-centered
level: page_shell
component_type: container
layout_direction: column
parent_id: 
description: centered single column page for login or sign up form, centered vertically and horizontally
---

```jsx
export default function App() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-gray-50 p-4">
      <div className="w-full max-w-md rounded-xl bg-white p-8 shadow">{/* Form */}</div>
    </div>
  );
}
```
