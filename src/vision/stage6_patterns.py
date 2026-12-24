"""
Stage 6: Pattern / Subtree Detection (ISSUE-020 & ISSUE-021).

Identifies repeated sibling subtrees in linear O(n) time using the frozen
structural signature format from ``docs/architecture/structural_signature_spec.md`` and
annotates ``repeated_pattern`` with ``instance_count``,
``suggested_component_name``, and ``variable_props``.
"""

from typing import Dict, List, Optional, Sequence

from src.common.structural_signature import compute_signature  # noqa: F401
from src.common.types import RepeatedPattern, UIRNode

# Spec section 7 reference shapes (container child types -> component name)
_REFERENCE_SHAPES: Dict[tuple, str] = {
    ("image", "text_block", "text_block", "button"): "Card",
    ("image", "text_block"): "MediaItem",
    ("icon", "text_block", "text_block"): "ListItem",
    ("icon", "link"): "NavLink",
    ("text_block", "input"): "FormField",
}

_STYLE_FIELDS = ("background", "border", "rounded", "shadow")
_REPEATABLE_LEAF_TYPES = frozenset({"card", "container", "section"})


def _size_bucket(node: UIRNode, step: float = 32.0) -> tuple:
    return (int(round(node.bounds.w / step)), int(round(node.bounds.h / step)))


def _pascal_case(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_") if part)


def subtree_signatures(root: UIRNode) -> Dict[str, str]:
    """
    Compute ``{node.id: signature}`` for every node under ``root`` in O(n) time.
    Matches ``src.common.structural_signature.compute_signature(node.to_dict())``.
    """
    sigs: Dict[str, str] = {}
    # Post-order iterative traversal: (node, children_pushed)
    stack: List[tuple] = [(root, False)]
    while stack:
        node, visited = stack.pop()
        if visited or not node.children:
            if not node.children:
                sigs[node.id] = node.type
            else:
                child_sigs = ",".join(sigs[c.id] for c in node.children)
                sigs[node.id] = f"{node.type}({child_sigs})"
        else:
            stack.append((node, True))
            for child in reversed(node.children):
                stack.append((child, False))
    return sigs


def variable_props(members: Sequence[UIRNode]) -> List[str]:
    """
    Walk structurally identical ``members`` in lockstep and return relative
    dotted field paths where ``text``, ``child_text_nodes``, or
    ``style_hints.*`` differ across instances.
    """
    if len(members) < 2:
        return []
    props: List[str] = []

    def walk(nodes: Sequence[UIRNode], prefix: str) -> None:
        texts = [n.text for n in nodes]
        if any(t != texts[0] for t in texts):
            props.append(f"{prefix}.text" if prefix else "text")

        ctns = [[t.text for t in n.child_text_nodes] for n in nodes]
        if any(c != ctns[0] for c in ctns):
            props.append(f"{prefix}.child_text_nodes" if prefix else "child_text_nodes")

        for sf in _STYLE_FIELDS:
            vals = [getattr(n.style_hints, sf) for n in nodes]
            if any(v != vals[0] for v in vals):
                sh_path = f"{prefix}.style_hints.{sf}" if prefix else f"style_hints.{sf}"
                props.append(sh_path)

        for idx in range(len(nodes[0].children)):
            child_prefix = f"{prefix}.children[{idx}]" if prefix else f"children[{idx}]"
            walk([n.children[idx] for n in nodes], child_prefix)

    walk(members, "")
    return props


def suggest_component_name(node: UIRNode) -> Optional[str]:
    """Return a PascalCase component name from the spec lookup table, or None."""
    if node.type == "container":
        child_types = tuple(c.type for c in node.children)
        return _REFERENCE_SHAPES.get(child_types)
    return _pascal_case(node.type) or None


def detect_patterns(root: UIRNode) -> UIRNode:
    """
    Group same-level non-leaf siblings with identical structural signatures and
    annotate ``repeated_pattern`` on every member of groups with >= 2 instances.
    """
    sigs = subtree_signatures(root)
    stack: List[UIRNode] = [root]

    while stack:
        parent = stack.pop()
        by_sig: Dict[str, List[UIRNode]] = {}
        for child in parent.children:
            by_sig.setdefault(sigs[child.id], []).append(child)

        for members in by_sig.values():
            if len(members) >= 2 and members[0].children:
                vprops = variable_props(members)
                comp_name = suggest_component_name(members[0])
                for m in members:
                    m.repeated_pattern = RepeatedPattern(
                        is_repeated=True,
                        instance_count=len(members),
                        suggested_component_name=comp_name,
                        variable_props=list(vprops),
                    )
            elif (
                len(members) >= 2
                and not members[0].children
                and members[0].type in _REPEATABLE_LEAF_TYPES
            ):
                by_bucket: Dict[tuple, List[UIRNode]] = {}
                for m in members:
                    by_bucket.setdefault(_size_bucket(m), []).append(m)
                for group in by_bucket.values():
                    if len(group) >= 2:
                        vprops = variable_props(group)
                        comp_name = suggest_component_name(group[0])
                        for m in group:
                            m.repeated_pattern = RepeatedPattern(
                                is_repeated=True,
                                instance_count=len(group),
                                suggested_component_name=comp_name,
                                variable_props=list(vprops),
                            )
                    else:
                        for m in group:
                            m.repeated_pattern = None
            else:
                for m in members:
                    m.repeated_pattern = None

        stack.extend(parent.children)

    return root
