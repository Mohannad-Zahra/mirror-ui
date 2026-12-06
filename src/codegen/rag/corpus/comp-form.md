---
id: comp-form
level: component
component_type: form
layout_direction: column
parent_id: 
description: login form with email and password inputs and a submit button
---

```jsx
<form className="flex flex-col gap-3">
  <input type="email" placeholder="Email" className="rounded-lg border px-3 py-2" />
  <input type="password" placeholder="Password" className="rounded-lg border px-3 py-2" />
  <button className="rounded-lg bg-blue-600 py-2 text-white">Submit</button>
</form>
```
