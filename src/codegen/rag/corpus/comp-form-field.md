---
id: comp-form-field
level: component
component_type: container
layout_direction: column
parent_id: section-login-form
description: form field group with a label above a text input
---

```jsx
export default function FormField({ label, placeholder }) {
  return (
    <div className="flex flex-col gap-1">
      <label className="text-sm font-medium text-gray-700">{label}</label>
      <input type="text" placeholder={placeholder} className="rounded-lg border px-3 py-2 focus:ring-2 focus:ring-blue-500" />
    </div>
  );
}
```
