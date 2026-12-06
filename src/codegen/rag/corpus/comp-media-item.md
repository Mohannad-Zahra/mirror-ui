---
id: comp-media-item
level: component
component_type: container
layout_direction: row
parent_id: 
description: media item with an image on the left and a title text on the right
---

```jsx
export default function MediaItem({ imageSrc, title }) {
  return (
    <div className="flex items-center gap-3">
      <img src={imageSrc} alt="" className="h-12 w-12 rounded-lg object-cover" />
      <span className="font-medium">{title}</span>
    </div>
  );
}
```
