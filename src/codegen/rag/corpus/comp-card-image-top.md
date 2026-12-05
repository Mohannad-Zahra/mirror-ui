---
id: comp-card-image-top
level: component
component_type: card
layout_direction: column
parent_id: section-card-grid
description: card with image at the top, title heading, description paragraph and button
---

```jsx
export default function Card({ imageSrc, title, description, buttonText }) {
  return (
    <div className="overflow-hidden rounded-xl border bg-white shadow-sm">
      <img src={imageSrc} alt="" className="h-48 w-full object-cover" />
      <div className="flex flex-col gap-2 p-4">
        <h3 className="text-lg font-semibold">{title}</h3>
        <p className="text-gray-600">{description}</p>
        <button className="mt-2 rounded-lg bg-blue-600 px-4 py-2 text-white">{buttonText}</button>
      </div>
    </div>
  );
}
```
