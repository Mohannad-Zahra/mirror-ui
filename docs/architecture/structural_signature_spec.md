# Structural Signature Specification

| | |
|---|---|
| **Status** | Draft – awaiting sign-off (Member 5, Member 3) |
| **Spec version** | 1.0.0 (applies to UIR v1.0.0) |
| **Tracking** | US-01 (#54) · ISSUE-002 (#2) · UQ-02 in [`MIRROR_UI_UNIFIED_SPEC.md`](../Project%20Vision/MIRROR_UI_UNIFIED_SPEC.md) |
| **Audience** | Pipeline 1 (Stage 6 pattern detection), Pipeline 2 (`SubtreeHashTool`), reviewers |
| **Reference implementation** | [`src/common/structural_signature.py`](../../src/common/structural_signature.py) |
| **Test vectors** | [`tests/fixtures/structural_signature_vectors.json`](../../tests/fixtures/structural_signature_vectors.json), [`tests/test_structural_signature.py`](../../tests/test_structural_signature.py) |

## 1. Summary

A **structural signature** is a deterministic string that encodes the *shape* of a UIR subtree (element types and nesting only). Two sibling subtrees with equal signatures are structurally identical and are candidates for a reusable component. This document freezes the exact encoding so both pipelines always agree.

## 2. Motivation

Stage 6 sets `repeated_pattern` flags; `SubtreeHashTool` independently recomputes signatures to verify them (unified spec §2.2, §2.4). If the two implementations encode differently, flags disagree silently and componentization breaks. A frozen, testable encoding removes that risk (US-01 Scenario 2: *identical canonical signatures*).

## 3. Conventions

The key words "MUST", "MUST NOT", "SHOULD", "SHOULD NOT" and "MAY" are to be interpreted as described in BCP 14 ([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119), [RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all capitals.

**Terms.** *Node*: a `UIRNode` per [`ui_tree.schema.json`](../schemas/ui_tree.schema.json). *Type label*: the node's `type`, one of the 26 vocabulary values. *Siblings*: nodes with the same `parent_id`.

## 4. Definition (normative)

```
sig(N) = N.type                                           if N has no children
sig(N) = N.type "(" sig(c1) "," sig(c2) "," … "," sig(ck) ")"   otherwise, c1..ck = N.children in array order
```

1. The signature MUST be computed depth-first over the full subtree rooted at the node (nested children are encoded recursively, not flattened).
2. Children MUST be visited in `children` array order. Implementations MUST NOT sort or reorder them.
3. Labels MUST be the exact `type` string (case-sensitive, e.g. `text_block`).
4. The separator is a single comma; the output MUST NOT contain whitespace.
5. Only `type` and `children` are read. `id`, `bounds`, `text`, `child_text_nodes`, `style_hints`, `direction`, `gap`, `align`, `justify`, `parent_id` and `repeated_pattern` MUST NOT affect the result.
6. The canonical signature is the **raw string**. Implementations MAY hash it internally (e.g. for dict keys or memory), but any hash MUST NOT be exchanged between pipelines or persisted in the UIR.
7. Cost is O(n) in subtree size. Implementations SHOULD be iterative (the reference one is) so deep trees do not hit recursion limits.

### 4.1 Edge cases (normative)

| Case | Rule | Result |
|---|---|---|
| Leaf (`children` is `[]`, missing or `null`) | Bare type, no parentheses | `button` |
| Empty container | Same as leaf | `container` |
| Single child | Parentheses, no trailing comma | `container(text_block)` |
| `child_text_nodes` entries | Not tree children; MUST be excluded | `card` stays `card` |
| Orphaned text node (a `text_block` with no parent, or evaluated alone) | Leaf | `text_block` |
| Same children, different order | Different signatures | `container(image,button)` ≠ `container(button,image)` |
| Invalid input: non-dict node, missing/empty/non-string `type`, non-list `children` | MUST raise `ValueError` | – |

The function does **not** validate `type` against the 26-type vocabulary; schema validation (ISSUE-001) is the responsibility of the caller.

## 5. Using signatures for pattern grouping (informative)

- Two siblings belong to the same group iff their signatures are equal.
- A group is repeated only with **≥ 2** members; a lone child is never repeated (ISSUE-021).
- Leaf siblings (e.g. the two `input` fields in the login form) have trivial signatures. The UIR login example does **not** flag them, while it does flag the two `button(icon)` social-login buttons. Consumers therefore SHOULD only group nodes that have at least one child. *(Open question OQ-1.)*
- `variable_props` (differing `text` / `style_hints` across group members) are computed by Stage 6 after grouping; they are not part of the signature.
- `suggested_component_name` assignment is out of scope here (ISSUE-020).

## 6. Worked example: login page (normative test vector)

Source: [`schemas/examples/login_form/ui_tree.json`](../schemas/examples/login_form/ui_tree.json). Containment (types only):

```
container (root_page)
├── header (top_header)
│   ├── navbar (brand_nav)
│   │   ├── icon            (brand_logo)
│   │   └── text_block      (brand_title)
│   └── link                (signup_link)
├── section (auth_section)
│   └── card (login_card)
│       ├── form (login_form)
│       │   ├── input       (email_input)
│       │   ├── input       (password_input)
│       │   ├── select      (region_select)
│       │   ├── container   (form_options_row)
│       │   │   ├── checkbox (remember_checkbox)
│       │   │   └── link     (forgot_password_link)
│       │   └── button      (submit_button)
│       ├── divider         (oauth_divider)
│       └── container       (oauth_grid)
│           ├── button      (oauth_google_btn)  └── icon
│           └── button      (oauth_github_btn)  └── icon
└── footer (page_footer)
```

Bottom-up derivation of selected nodes:

| Node | Derivation | Signature |
|---|---|---|
| `brand_nav` | `navbar` + `icon`, `text_block` | `navbar(icon,text_block)` |
| `top_header` | `header` + `navbar(…)`, `link` | `header(navbar(icon,text_block),link)` |
| `form_options_row` | `container` + `checkbox`, `link` | `container(checkbox,link)` |
| `login_form` | `form` + `input`,`input`,`select`,`container(…)`,`button` | `form(input,input,select,container(checkbox,link),button)` |
| `oauth_google_btn` / `oauth_github_btn` | `button` + `icon` | `button(icon)` (equal → group of 2) |
| `oauth_grid` | `container` + two `button(icon)` | `container(button(icon),button(icon))` |
| `page_footer` | leaf | `footer` |

**Root signature (`root_page`):**

```
container(header(navbar(icon,text_block),link),section(card(form(input,input,select,container(checkbox,link),button),divider,container(button(icon),button(icon)))),footer)
```

Sibling grouping check: under `oauth_grid` both children have signature `button(icon)` → one group, `instance_count = 2`, matching the example's `repeated_pattern` flags. Under `login_form`, children signatures are `input, input, select, container(checkbox,link), button`; the `input` pair is the leaf case in §5.

## 7. Small reference patterns (normative test vectors)

| Pattern | Containment | Signature |
|---|---|---|
| Card | `container` → `image`, `text_block`, `text_block`, `button` | `container(image,text_block,text_block,button)` |
| MediaItem | `container` → `image`, `text_block` | `container(image,text_block)` |
| ListItem | `container` → `icon`, `text_block`, `text_block` | `container(icon,text_block,text_block)` |
| NavLink | `container` → `icon`, `link` | `container(icon,link)` |
| FormField | `container` → `text_block`, `input` | `container(text_block,input)` |

These five structures are defined by this spec as representative examples (the earlier "Section 6 table" came from the superseded backlog and is not in the unified spec). The pattern names are labels for readability only; they are not an output of this function.

## 8. Alternatives considered

| Option | Verdict |
|---|---|
| **Raw nested string (chosen)** | Human-readable, debuggable in logs and diffs, collision-free, trivially identical across languages. |
| Cryptographic hash (e.g. SHA-1) of the string | Fixed size, but unreadable, adds no correctness, and hash choice becomes another contract to freeze. Not needed at UI-tree scale. Allowed only as an internal optimisation (§4.6). |
| Flat child-type list (`container(image,text,…)` without recursion) | Cannot distinguish `container(button(icon))` from `container(button)`; produces false positives. |
| Order-insensitive (sorted children) | Would merge visually different layouts (e.g. image-left vs image-right). |
| Include layout/style fields (`direction`, `gap`) | Makes near-identical components diverge; those differences are handled as `variable_props`/style props downstream. |
| Do nothing | Flags disagree silently between pipelines. Rejected. |

## 9. Conformance

An implementation conforms if it returns exactly the `expected` strings for every vector in [`structural_signature_vectors.json`](../../tests/fixtures/structural_signature_vectors.json) (including the login-page nodes) and raises `ValueError` for the invalid inputs in §4.1. Both pipelines SHOULD import `compute_signature` from `src.common.structural_signature` rather than re-implement it; `SubtreeHashTool` MUST pass the same vectors if it does.

## 10. Versioning & change policy

- Spec version follows SemVer and tracks the UIR contract version.
- Any change to the output string for an existing input is a **breaking (MAJOR)** change and requires re-validation of both pipelines.
- Adding new type labels to the UIR vocabulary requires no change here (labels are opaque strings).
- Changes require sign-off from both pipeline owners.

## 11. Consumers

| Consumer | Use |
|---|---|
| Stage 6 `detect_patterns()` (ISSUE-020/021) | Group sibling subtrees, set `repeated_pattern` |
| `SubtreeHashTool` (Pipeline 2) | Recompute signatures, log discrepancies; MUST NOT modify the UIR |

## 12. Open questions

| ID | Question | Proposed answer |
|---|---|---|
| OQ-1 | Should leaf-only siblings (e.g. `input`,`input`) ever be flagged repeated? | **Resolved (US-03 / ISSUE-020):** No — only nodes with ≥ 1 child are grouped, matching the login example and `verify_repeated_patterns()`. |

## 13. Sign-off

Per ISSUE-002, both reviewers confirm in a PR comment before merge:

- [ ] Member 5
- [ ] Member 3
