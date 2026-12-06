---
id: comp-card-horizontal
level: component
component_type: card
layout_direction: row
parent_id: 
description: horizontal card with image on the left and text content on the right
---

```jsx
export default function MediaCard({ imageSrc, title, description }) {
  return (
    <div className="flex gap-4 rounded-xl border bg-white p-4">
      <img src={imageSrc} alt="" className="h-24 w-24 rounded-lg object-cover" />
      <div><h3 className="font-semibold">{title}</h3><p className="text-gray-600">{description}</p></div>
    </div>
  );
}
```
