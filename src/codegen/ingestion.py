"""
ISSUE-028: IngestionAgent core (Pipeline 2, step 1). No LLM, no ADK import (see adk_agents.py).

Reads ui_tree.json, validates it against docs/schemas/ui_tree.schema.json and reports every
violation as (node_id, field, violation). Set MIRROR_UI_SCHEMA to validate against another schema file.
One check the schema cannot express: node ids must be unique (componentization keys on them).
"""

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = Path(os.environ.get("MIRROR_UI_SCHEMA") or REPO_ROOT / "docs" / "schemas" / "ui_tree.schema.json")
_VALIDATOR = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


@dataclass
class UIRViolation:
    node_id: Optional[str]  # None for document-level problems (modality, image_dimensions, ...)
    field: str
    violation: str
    path: str  # JSON path, e.g. $.root.children[1].bounds.w

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        where = f"node '{self.node_id}'" if self.node_id else "document"
        return f"{where}, field '{self.field}': {self.violation}"


class UIRValidationError(ValueError):
    def __init__(self, violations: List[UIRViolation]):
        self.violations = violations
        super().__init__("UIR validation failed:\n" + "\n".join(f"  {v}" for v in violations))


def _json_path(parts) -> str:
    return "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in parts)


def _locate(doc: Any, parts) -> tuple:
    """Return (nearest enclosing node id, remaining field path) for an error path."""
    cur, node_id, rest = doc, None, []
    for p in parts:
        try:
            cur = cur[p]
        except (KeyError, IndexError, TypeError):
            rest.append(p)
            continue
        if isinstance(cur, dict) and isinstance(cur.get("id"), str) and "type" in cur:
            node_id, rest = cur["id"], []
        else:
            rest.append(p)
    field = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in rest).lstrip(".")
    return node_id, field


def _flatten(e):
    """oneOf wraps the useful errors (repeated_pattern is RepeatedPattern|null): report branch 0's."""
    if e.validator == "oneOf" and e.context:
        for c in e.context:
            if c.schema_path[0] == 0:
                yield from _flatten(c)
    else:
        yield e


def _violation(doc: Any, e) -> UIRViolation:
    node_id, field = _locate(doc, e.absolute_path)
    path = _json_path(e.absolute_path)
    msg = e.message
    if e.validator == "required":
        m = re.match(r"'(.+)' is a required property", msg)
        field = f"{field}.{m.group(1)}".lstrip(".") if m else field
        msg = "required field is missing"
    elif e.validator == "additionalProperties":
        names = re.findall(r"'([^']+)' was unexpected", msg) or re.findall(r"\('([^']+)'", msg)
        field = f"{field}.{names[0]}".lstrip(".") if names else field
        msg = "unknown field is not allowed"
    return UIRViolation(node_id, field or "(node)", msg, path)


def validate_ui_tree(doc: Any) -> List[UIRViolation]:
    """Return every violation (empty list = valid). Never raises, never modifies doc."""
    seen = {(v.path, v.violation): v for v in (_violation(doc, x) for e in _VALIDATOR.iter_errors(doc) for x in _flatten(e))}
    violations = sorted(seen.values(), key=lambda v: v.path)
    if not violations:
        ids, stack = set(), [("$.root", doc["root"])]
        while stack:
            path, n = stack.pop()
            if n["id"] in ids:
                violations.append(UIRViolation(n["id"], "id", f"duplicate node id {n['id']!r}", f"{path}.id"))
            ids.add(n["id"])
            stack.extend(reversed([(f"{path}.children[{i}]", c) for i, c in enumerate(n["children"])]))
    return violations


def ingest_ui_tree(path: Union[str, Path]) -> Dict[str, Any]:
    """Read ui_tree.json from `path` and return it if valid.

    Raises FileNotFoundError (hard failure), UIRValidationError (invalid JSON or schema violations).
    """
    with open(path, "r", encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            raise UIRValidationError([UIRViolation(None, "(file)", f"invalid JSON: {e}", "$")]) from e
    violations = validate_ui_tree(doc)
    if violations:
        raise UIRValidationError(violations)
    return doc
