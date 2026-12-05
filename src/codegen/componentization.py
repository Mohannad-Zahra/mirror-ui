"""
ISSUE-029: SubtreeHashTool + ComponentizationAgent core (Pipeline 2, step 2). No ADK import (see adk_agents.py).

SubtreeHashTool (verify_repeated_patterns): recompute structural signatures with the shared
compute_signature() (ISSUE-002), compare with Person 1's `repeated_pattern` flags and log discrepancies
with node IDs. It never modifies the UIR and does not crash when flags are absent.

ComponentizationAgent (componentize): for every repeated pattern, name the component and diff
variable vs. constant fields into typed props; the instances are replaced by one `component_list` node.
Names come from an optional `namer` (e.g. naming.vllm_namer), then Person 1's suggested_component_name,
then a heuristic. The LLM call itself is not made here.
"""

import logging
import re
from typing import Any, Dict, List

from src.codegen.ingestion import UIRValidationError, validate_ui_tree
from src.common.structural_signature import compute_signature

log = logging.getLogger(__name__)


# ----------------------------------------------------------------- SubtreeHashTool
def _kids(n) -> List[Dict[str, Any]]:
    return n.get("children") or []


def signatures(root) -> Dict[int, str]:
    """{id(node): signature} for every node under root, via the shared compute_signature()."""
    out, stack = {}, [root]
    while stack:
        n = stack.pop()
        out[id(n)] = compute_signature(n)
        stack.extend(_kids(n))
    return out


def find_repeated_groups(root, sigs=None):
    """Every set of >=2 identical-signature sibling subtrees, at any depth.
    Leaf-only groups (e.g. two text_block siblings) are ignored: they are not componentizable."""
    sigs = sigs or signatures(root)
    groups = []

    def go(n):
        by = {}
        for c in _kids(n):
            by.setdefault(sigs[id(c)], []).append(c)
        for sig, members in by.items():
            if len(members) >= 2 and _kids(members[0]):
                groups.append({"parent_id": n.get("id"), "signature": sig,
                               "node_ids": [m.get("id") for m in members], "nodes": members})
        for c in _kids(n):
            go(c)

    go(root)
    return groups


def verify_flags(root, sigs=None):
    """Compare Person 1's repeated_pattern flags with the recomputed groups (leaf nodes are not checked).
    Kinds: missing_flag, count_mismatch, false_flag."""
    group_size = {nid: len(g["node_ids"]) for g in find_repeated_groups(root, sigs) for nid in g["node_ids"]}
    issues = []

    def go(n):
        rp = n.get("repeated_pattern")
        flagged = bool(rp and rp.get("is_repeated"))
        size = group_size.get(n.get("id"))
        if not _kids(n):
            pass
        elif size and not flagged:
            issues.append({"kind": "missing_flag", "node_id": n.get("id"),
                           "detail": f"has {size - 1} identical sibling(s) but is_repeated is not true"})
        elif size and rp.get("instance_count") != size:
            issues.append({"kind": "count_mismatch", "node_id": n.get("id"),
                           "detail": f"instance_count {rp.get('instance_count')} != recomputed {size}"})
        elif flagged and not size:
            issues.append({"kind": "false_flag", "node_id": n.get("id"),
                           "detail": "flagged is_repeated but has no identical sibling"})
        for c in _kids(n):
            go(c)

    go(root)
    return issues


def verify_repeated_patterns(ui_tree: dict) -> dict:
    """SubtreeHashTool (ADK FunctionTool target). Recomputes structural signatures for a UIR dict and
    compares them with the repeated_pattern flags.

    Returns {"groups": [{"parent_id", "signature", "node_ids"}], "discrepancies": [{"kind", "node_id",
    "detail"}]} where kind is missing_flag, count_mismatch or false_flag. Discrepancies are also logged
    (WARNING, with node IDs). The input is never modified.
    """
    root = ui_tree["root"]
    sigs = signatures(root)
    groups = [{k: g[k] for k in ("parent_id", "signature", "node_ids")} for g in find_repeated_groups(root, sigs)]
    discrepancies = verify_flags(root, sigs)
    for d in discrepancies:
        log.warning("SubtreeHashTool: %s on node '%s': %s", d["kind"], d["node_id"], d["detail"])
    return {"groups": groups, "discrepancies": discrepancies}


# ------------------------------------------------------------ ComponentizationAgent
_TYPE_NAMES = {"navbar": "NavBar", "form": "Form", "card": "Card"}
# Spec section 7 reference shapes (container child types -> label)
_SHAPES = {("image", "text_block", "text_block", "button"): "Card", ("image", "text_block"): "MediaItem",
           ("icon", "text_block", "text_block"): "ListItem", ("icon", "link"): "NavLink",
           ("text_block", "input"): "FormField"}
_PROP_BASE = {"text_block": "text", "input": "placeholder", "textarea": "placeholder"}


def _pascal(s):
    s = "".join(w[0].upper() + w[1:] for w in re.findall(r"[A-Za-z0-9]+", s or ""))
    return s if s and s[0].isalpha() else "Item"


def heuristic_name(node):
    """Fallback namer. Swap in an LLM namer via componentize(namer=...)."""
    t = node["type"]
    seq = tuple(c["type"] for c in node["children"])
    kids = set(seq)
    if t != "container":
        return _pascal(_TYPE_NAMES.get(t, t))
    if seq in _SHAPES:
        return _SHAPES[seq]
    if "button" in kids and kids & {"input", "select", "textarea"}:
        return "Form"
    if "image" in kids and kids & {"text_block", "button", "link"}:
        return "Card"
    if kids and kids <= {"link", "text_block", "tab"} and node.get("direction") == "row":
        return "NavBar"
    return "Item"


def _name(members, sig, namer):
    name = namer(members[0], sig) if namer else None
    name = name or next((m["repeated_pattern"]["suggested_component_name"] for m in members
                         if m.get("repeated_pattern") and m["repeated_pattern"]["suggested_component_name"]), None)
    return _pascal(name or heuristic_name(members[0]))


def _camel(t):
    p = t.split("_")
    return p[0] + "".join(x.title() for x in p[1:])


def _extract(members):
    """Walk all instances in lockstep (identical structure). A field that differs across
    instances becomes a prop; a constant field is hardcoded in the template.
    Returns (template, props, per_instance_values, warnings)."""
    props, warnings, counts = [], [], {}
    values = [{} for _ in members]

    def prop_name(base):
        counts[base] = counts.get(base, 0) + 1
        return base if counts[base] == 1 else f"{base}{counts[base]}"

    def build(nodes, path):
        t = {"type": nodes[0]["type"]}
        for k in ("direction", "gap", "align", "justify", "style_hints"):
            vs = [n.get(k) for n in nodes]
            if any(v != vs[0] for v in vs):
                warnings.append(f"{path or 'root'}: instances differ in {k}; template uses the first instance")
            if vs[0] is not None:
                t[k] = vs[0]
        for k, ptype, base in (("text", "string", _PROP_BASE.get(nodes[0]["type"]) or _camel(nodes[0]["type"]) + "Text"),
                               ("child_text_nodes", "string[]", "childTexts")):
            # child_text_nodes entries carry per-instance bounds, so compare and expose their text only
            vs = [n[k] if k == "text" else [c["text"] for c in n[k]] for n in nodes]
            if any(v != vs[0] for v in vs):
                name = prop_name(base)
                props.append({"name": name, "type": ptype, "path": path or "root"})
                for i, v in enumerate(vs):
                    values[i][name] = v
                t[k] = {"$prop": name}
            elif vs[0] is not None and vs[0] != []:
                t[k] = vs[0]
        t["children"] = [build([n["children"][i] for n in nodes], f"{path}.{i}" if path else str(i))
                         for i in range(len(nodes[0]["children"]))]
        return t

    return build(members, ""), props, values, warnings


def _union(nodes):
    x = min(n["bounds"]["x"] for n in nodes)
    y = min(n["bounds"]["y"] for n in nodes)
    return {"x": x, "y": y,
            "w": max(n["bounds"]["x"] + n["bounds"]["w"] for n in nodes) - x,
            "h": max(n["bounds"]["y"] + n["bounds"]["h"] for n in nodes) - y}


def componentize(doc, namer=None):
    """Validate (fail fast), then promote repeated non-leaf sibling subtrees to components.

    Identical signatures share one component even under different parents.
    Only top-most groups are promoted; patterns nested inside a promoted template stay inline
    (known limit: no nested componentization yet).
    """
    violations = validate_ui_tree(doc)
    if violations:
        raise UIRValidationError(violations)
    root = doc["root"]
    sigs = signatures(root)
    flag_issues = verify_flags(root, sigs)
    flagged_ids = {i["node_id"] for i in flag_issues}

    def promotable(by, c):
        return len(by[sigs[id(c)]]) >= 2 and bool(c["children"])

    def group_children(n):
        by = {}
        for c in n["children"]:
            by.setdefault(sigs[id(c)], []).append(c)
        return by

    by_sig, parents = {}, {}  # signature -> member nodes (document order) / parent ids

    def collect(n):
        by = group_children(n)
        for sig, ms in by.items():
            if len(ms) >= 2 and ms[0]["children"]:
                by_sig.setdefault(sig, []).extend(ms)
                parents.setdefault(sig, []).append(n["id"])
        for c in n["children"]:
            if not promotable(by, c):
                collect(c)

    collect(root)

    components, values, warnings, used = {}, {}, [], set()
    for sig, ms in by_sig.items():
        template, props, vals, warns = _extract(ms)
        name, i = _name(ms, sig, namer), 1
        base = name
        while name in used:
            i += 1
            name = f"{base}{i}"
        used.add(name)
        components[sig] = {"name": name, "signature": sig,
                           "instance_count": len(ms), "used_in": parents[sig],
                           "flag_verified": not any(m["id"] in flagged_ids for m in ms),
                           "template": template, "props": props}
        warnings += [f"{name} {w}" for w in warns]
        for m, v in zip(ms, vals):
            values[m["id"]] = v

    def rewrite(n):
        by = group_children(n)
        kids, done = [], set()
        for c in n["children"]:
            sig = sigs[id(c)]
            if promotable(by, c):
                if sig in done:
                    continue
                done.add(sig)
                ms = by[sig]
                kids.append({"id": f"{n['id']}.{components[sig]['name']}", "type": "component_list",
                             "component": components[sig]["name"], "parent_id": n["id"],
                             "bounds": _union(ms), "children": [],
                             "items": [{"node_id": m["id"], "props": values[m["id"]], "bounds": m["bounds"]}
                                       for m in ms]})
            else:
                kids.append(rewrite(c))
        return {**n, "children": kids}

    return {"schema_version": doc["schema_version"], "modality": doc["modality"],
            "image_dimensions": doc["image_dimensions"], "root": rewrite(root),
            "components": list(components.values()),
            "flag_issues": flag_issues, "warnings": warnings}
