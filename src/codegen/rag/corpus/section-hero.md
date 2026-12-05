---
id: section-hero
level: section
component_type: section
layout_direction: column
parent_id: 
description: hero section with large heading, subtitle paragraph and primary call to action buttons centered
---

```jsx
export default function Hero({ title, subtitle }) {
  return (
    <section className="flex flex-col items-center gap-6 px-6 py-24 text-center">
      <h1 className="text-5xl font-bold tracking-tight">{title}</h1>
      <p className="max-w-2xl text-lg text-gray-600">{subtitle}</p>
      <div className="flex gap-4">
        <button className="rounded-lg bg-blue-600 px-6 py-3 text-white">Get started</button>
        <button className="rounded-lg border px-6 py-3">Learn more</button>
      </div>
    </section>
  );
}
```
