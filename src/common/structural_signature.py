"""
Structural signature computation (ISSUE-002).

Normative implementation of docs/architecture/structural_signature_spec.md. Shared by
Pipeline 1 (Stage 6 pattern detection) and Pipeline 2 (SubtreeHashTool) so that
`repeated_pattern` flags never disagree.
"""

from typing import Any, Dict, List


def _make_frame(node: Any) -> list:
    """Validate a node and build a traversal frame."""
    if not isinstance(node, dict):
        raise ValueError("node must be a dict")
    node_type = node.get("type")
    if not isinstance(node_type, str) or not node_type:
        raise ValueError("node 'type' must be a non-empty string")
    children = node.get("children")
    if children is None:
        children = []
    if not isinstance(children, list):
        raise ValueError("node 'children' must be a list")
    # Frame: [type, children, next_child_index, collected_child_signatures]
    return [node_type, children, 0, []]


def compute_signature(node: Dict[str, Any]) -> str:
    """
    Return the structural signature of a UIR node.

    - Leaf (``children`` missing or empty): the node's ``type``.
    - Otherwise: ``type(sig(child_1),sig(child_2),...)`` in ``children`` order,
      with no whitespace, computed depth-first.

    Only ``type`` and ``children`` are read. ``id``, ``bounds``, ``text``,
    ``child_text_nodes``, ``style_hints``, layout fields, ``parent_id`` and
    ``repeated_pattern`` never affect the result.

    Implemented iteratively (O(n)) so deep trees cannot hit the recursion limit.

    Raises:
        ValueError: if a node is not a dict, has a non-string/empty ``type``,
            or has a ``children`` value that is not a list.
    """
    stack: List[list] = [_make_frame(node)]
    result = ""
    while stack:
        frame = stack[-1]
        node_type, children, idx, sigs = frame
        if idx < len(children):
            frame[2] = idx + 1
            stack.append(_make_frame(children[idx]))
            continue
        sig = f"{node_type}({','.join(sigs)})" if children else node_type
        stack.pop()
        if stack:
            stack[-1][3].append(sig)
        else:
            result = sig
    return result
