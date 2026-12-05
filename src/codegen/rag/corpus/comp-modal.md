---
id: comp-modal
level: component
component_type: modal
layout_direction: column
parent_id: 
description: modal dialog with title, body text and action buttons over a dark overlay
---

```jsx
export default function Modal({ title, children, onClose }) {
  return (
    <div className="fixed inset-0 flex items-center justify-center bg-black/50">
      <div className="w-full max-w-md rounded-xl bg-white p-6 shadow-xl">
        <h2 className="text-xl font-semibold">{title}</h2>
        <div className="my-4 text-gray-600">{children}</div>
        <div className="flex justify-end gap-2">
          <button onClick={onClose} className="rounded-lg border px-4 py-2">Cancel</button>
          <button className="rounded-lg bg-blue-600 px-4 py-2 text-white">Confirm</button>
        </div>
      </div>
    </div>
  );
}
```
