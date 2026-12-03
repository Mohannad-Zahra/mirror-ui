"""
Data Types and Schemas for UI-to-Code Pipeline.
Shared across Vision Pipeline (Person 1) and Code Generation Pipeline (Person 2).
Uses standard Python dataclasses for simplicity and readability.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple


@dataclass
class BoundingBox:
    """
    Axis-aligned bounding box coordinates.
    Values represent pixels in the normalized image space.
    """
    x: float
    y: float
    w: float
    h: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "w": round(self.w, 2),
            "h": round(self.h, 2)
        }


@dataclass
class StyleHints:
    """
    Visual style attributes detected by the VLM.
    """
    background: Optional[str] = None
    border: Optional[str] = None
    rounded: Optional[str] = None
    shadow: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "background": self.background,
            "border": self.border,
            "rounded": self.rounded,
            "shadow": self.shadow
        }


@dataclass
class UIElement:
    """
    A single UI element detected by the VLM in Stage 2A.
    """
    id: str
    type: str
    bounds: BoundingBox
    style_hints: StyleHints

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "bounds": self.bounds.to_dict(),
            "style_hints": self.style_hints.to_dict()
        }


@dataclass
class Stage1Result:
    """
    Output produced by Stage 1 (Input Preprocessing).
    """
    normalized_image_path: str
    input_type: str                   # 'screenshot', 'wireframe', or 'sketch'
    resize_ratio: float               # normalized_size / original_size
    original_size: Tuple[int, int]    # (width, height)
    normalized_size: Tuple[int, int]  # (width, height)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "normalized_image_path": self.normalized_image_path,
            "input_type": self.input_type,
            "resize_ratio": self.resize_ratio,
            "original_size": list(self.original_size),
            "normalized_size": list(self.normalized_size)
        }


@dataclass
class Stage2AResult:
    """
    Output produced by Stage 2A (VLM Element Inference).
    """
    elements: List[UIElement] = field(default_factory=list)
    status: str = "success"           # 'success', 'partial', or 'failed'
    error_message: Optional[str] = None
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "error_message": self.error_message,
            "element_count": len(self.elements),
            "elements": [elem.to_dict() for elem in self.elements]
        }


@dataclass
class TextRegion:
    """
    A text region extracted by Stage 2B (OCR).

    Also serves as the UIR schema's ``ChildTextNode`` ({text, bounds, confidence}).
    """
    text: str
    bounds: BoundingBox
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "bounds": self.bounds.to_dict(),
            "confidence": self.confidence,
        }


@dataclass
class EnrichedUIElement(UIElement):
    """
    A Stage 2A element after Stage 3 spatial fusion with OCR text.
    """
    text: Optional[str] = None
    child_text_nodes: List[TextRegion] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["text"] = self.text
        d["child_text_nodes"] = [t.to_dict() for t in self.child_text_nodes]
        return d


@dataclass
class RepeatedPattern:
    """
    Repeated sibling-subtree metadata (schema ``RepeatedPattern``).
    ``is_repeated`` is always True when the object exists; a non-repeated node
    uses ``repeated_pattern = None`` instead.
    """
    instance_count: int
    suggested_component_name: Optional[str] = None
    variable_props: List[str] = field(default_factory=list)
    is_repeated: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_repeated": self.is_repeated,
            "instance_count": self.instance_count,
            "suggested_component_name": self.suggested_component_name,
            "variable_props": list(self.variable_props),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RepeatedPattern":
        return cls(
            instance_count=d["instance_count"],
            suggested_component_name=d.get("suggested_component_name"),
            variable_props=list(d.get("variable_props", [])),
            is_repeated=d.get("is_repeated", True),
        )


@dataclass
class UIRNode:
    """
    A node of the frozen UIR v1.0.0 tree (``docs/schemas/ui_tree.schema.json``,
    ``UIRNodeBase``). Carries every schema field. Layout fields default to the
    neutral leaf values so a node is always schema-valid when serialized.
    """
    id: str
    type: str
    bounds: BoundingBox
    style_hints: StyleHints
    text: Optional[str] = None
    child_text_nodes: List[TextRegion] = field(default_factory=list)
    direction: str = "none"
    gap: str = "none"
    align: str = "start"
    justify: str = "start"
    parent_id: Optional[str] = None
    children: List["UIRNode"] = field(default_factory=list)
    repeated_pattern: Optional[RepeatedPattern] = None

    @classmethod
    def from_enriched(cls, el: EnrichedUIElement) -> "UIRNode":
        """Stage 4 entry point: promote a fused element to a tree node."""
        return cls(
            id=el.id,
            type=el.type,
            bounds=el.bounds,
            style_hints=el.style_hints,
            text=el.text,
            child_text_nodes=list(el.child_text_nodes),
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UIRNode":
        """Build a node (and its subtree) from a ``ui_tree.json`` node dict."""
        rp = d.get("repeated_pattern")
        return cls(
            id=d["id"],
            type=d["type"],
            bounds=BoundingBox(**d["bounds"]),
            style_hints=StyleHints(**d["style_hints"]),
            text=d.get("text"),
            child_text_nodes=[
                TextRegion(
                    text=t["text"],
                    bounds=BoundingBox(**t["bounds"]),
                    confidence=t.get("confidence"),
                )
                for t in d.get("child_text_nodes", [])
            ],
            direction=d.get("direction", "none"),
            gap=d.get("gap", "none"),
            align=d.get("align", "start"),
            justify=d.get("justify", "start"),
            parent_id=d.get("parent_id"),
            children=[cls.from_dict(c) for c in d.get("children", [])],
            repeated_pattern=RepeatedPattern.from_dict(rp) if rp else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "bounds": self.bounds.to_dict(),
            "text": self.text,
            "child_text_nodes": [t.to_dict() for t in self.child_text_nodes],
            "style_hints": self.style_hints.to_dict(),
            "direction": self.direction,
            "gap": self.gap,
            "align": self.align,
            "justify": self.justify,
            "parent_id": self.parent_id,
            "children": [c.to_dict() for c in self.children],
            "repeated_pattern": (
                self.repeated_pattern.to_dict() if self.repeated_pattern else None
            ),
        }