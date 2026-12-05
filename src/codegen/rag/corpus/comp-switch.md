---
id: comp-switch
level: component
component_type: switch
layout_direction: none
parent_id: 
description: toggle switch with sliding knob
---

```jsx
<button role="switch" aria-checked={on} className={`h-6 w-11 rounded-full p-0.5 ${on ? "bg-blue-600" : "bg-gray-300"}`}><span className={`block h-5 w-5 rounded-full bg-white transition ${on ? "translate-x-5" : ""}`} /></button>
```
