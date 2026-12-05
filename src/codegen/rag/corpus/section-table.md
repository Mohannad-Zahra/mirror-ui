---
id: section-table
level: section
component_type: table
layout_direction: none
parent_id: 
description: data table with a header row and striped body rows
---

```jsx
export default function DataTable({ columns, rows }) {
  return (
    <table className="w-full text-left text-sm">
      <thead className="bg-gray-100 text-gray-700"><tr>{columns.map((c) => <th key={c} className="px-4 py-2">{c}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i} className="odd:bg-white even:bg-gray-50">{r.map((v, j) => <td key={j} className="px-4 py-2">{v}</td>)}</tr>)}</tbody>
    </table>
  );
}
```
