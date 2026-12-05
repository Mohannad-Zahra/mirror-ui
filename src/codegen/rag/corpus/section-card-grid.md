---
id: section-card-grid
level: section
component_type: section
layout_direction: grid
parent_id: 
description: section with a heading above a responsive grid of cards in three columns
---

```jsx
export default function CardGrid({ title, items }) {
  return (
    <section className="px-6 py-16">
      <h2 className="mb-8 text-3xl font-bold">{title}</h2>
      <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
        {items.map((item) => <Card key={item.id} {...item} />)}
      </div>
    </section>
  );
}
```
