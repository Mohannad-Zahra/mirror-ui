---
id: section-login-form
level: section
component_type: form
layout_direction: column
parent_id: 
description: form section with labeled inputs stacked vertically and a submit button
---

```jsx
export default function LoginForm() {
  return (
    <form className="flex flex-col gap-4">
      <h2 className="text-2xl font-bold">Welcome back</h2>
      <input type="email" placeholder="Email" className="rounded-lg border px-3 py-2 focus:ring-2 focus:ring-blue-500" />
      <input type="password" placeholder="Password" className="rounded-lg border px-3 py-2 focus:ring-2 focus:ring-blue-500" />
      <button type="submit" className="rounded-lg bg-blue-600 py-2 text-white">Log in</button>
    </form>
  );
}
```
