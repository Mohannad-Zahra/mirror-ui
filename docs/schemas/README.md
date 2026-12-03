# UIR v1.0.0 Schema Contract (`ui_tree.schema.json`)

The **Intermediate UI Representation (`ui_tree.json`)** is the frozen, framework-agnostic contract between **Pipeline 1 (CV & Spatial Parsing)** and **Pipeline 2 (Google ADK Multi-Agent Code Synthesis)**.

- **Schema File:** [ui_tree.schema.json](file:///b:/Akuma/Uni/mirror-ui/docs/schemas/ui_tree.schema.json) (JSON Schema Draft 2020-12)
- **Reference Example:** [login_form/ui_tree.json](file:///b:/Akuma/Uni/mirror-ui/docs/schemas/examples/login_form/ui_tree.json)
- **Output Filename Convention:** `ui_tree.json`
- **Coordinate Convention:** **Original input pixel space** (not normalized `[0, 1]` or resized `<=1280px` space), with **top-left origin `(0, 0)`**.

---

## Top-Level Fields

| Field | Type | Allowed Values | Required | Nullable | Description |
|---|---|---|---|---|---|
| `schema_version` | `string` | `"1.0.0"` (const) | Yes | No | Frozen UIR contract version. |
| `modality` | `string` | `"screenshot"`, `"wireframe"`, `"sketch"` | Yes | No | Input visual modality used to gate downstream multimodal steps. |
| `image_dimensions` | `object` | `{ width: int >= 1, height: int >= 1 }` | Yes | No | Original input image dimensions in pixels. |
| `root` | `UIRRootNode` | `UIRNode` with `parent_id: null` | Yes | No | Root of the containment tree. |

---

## Node Fields (`UIRNode`)

| Field | Type | Allowed Values | Required | Nullable | Description |
|---|---|---|---|---|---|
| `id` | `string` | Non-empty string | Yes | No | Unique node ID within the tree. |
| `type` | `string` | 26-type vocabulary (see below) | Yes | No | Semantic UI element type (separated from layout). |
| `bounds` | `object` | `{ x: >=0, y: >=0, w: >0, h: >0 }` | Yes | No | Bounding box in original pixel space. |
| `text` | `string \| null` | Any string or `null` | Yes | Yes | Primary OCR/element text, or `null` for non-text/container nodes. |
| `child_text_nodes` | `array` | `ChildTextNode[]` (`[]` if empty) | Yes | No | Multi-line OCR text regions `{ text, bounds, confidence? }` matched to a container. |
| `style_hints` | `object` | `{ background, border, rounded, shadow }` | Yes | No | Visual style hints; each inner field is `string \| null`. |
| `direction` | `string` | `"row"`, `"column"`, `"grid"`, `"none"` | Yes | No | Child layout flow direction. |
| `gap` | `string` | `"none"`, `"small"`, `"medium"`, `"large"` | Yes | No | Semantic spacing between children. |
| `align` | `string` | `"start"`, `"center"`, `"end"`, `"stretch"` | Yes | No | Cross-axis alignment of children. |
| `justify` | `string` | `"start"`, `"center"`, `"end"`, `"between"` | Yes | No | Main-axis distribution of children. |
| `parent_id` | `string \| null` | `null` for `root`; non-empty `string` for children | Yes | Root only | Parent node ID. |
| `children` | `array` | `UIRChildNode[]` (`[]` for leaves) | Yes | No | Contained child nodes. |
| `repeated_pattern` | `object \| null` | `RepeatedPattern` or `null` | Yes | Yes | `null` when not repeated; otherwise `{ is_repeated: true, instance_count: >=2, suggested_component_name: string \| null, variable_props: string[] }`. |

---

## Allowed `type` Vocabulary (26 Types)

- **Layout & Landmarks:** `container`, `section`, `header`, `footer`, `navbar`, `sidebar`, `card`, `modal`, `form`, `list`, `table`
- **Interactive Controls:** `button`, `input`, `select`, `textarea`, `checkbox`, `radio`, `switch`, `tab`, `link`
- **Media, Text & Indicators:** `text_block`, `image`, `icon`, `avatar`, `divider`, `badge`
