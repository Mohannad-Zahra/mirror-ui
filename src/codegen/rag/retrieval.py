"""
ISSUE-031: RAGRetrievalTool (hierarchical retrieval) and its ADK-friendly function wrapper.

RAGRetrievalTool(query, top_k=3) -> List[dict]: embeds the query, queries ChromaDB, returns the top-k
patterns (id, score, level, component_type, layout_direction, description, tailwind_classes, source_file,
code, match, few_shot). With no filters it searches the whole corpus. With level / ui_type /
layout_direction given, only matching patterns are returned; if those strict filters match nothing it
falls back to the same level (or the whole corpus when no level was given) and says so in `match`:
"exact" | "level_only" | "unfiltered". Unknown level / type / direction raise ValueError.
"""

from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from configs.config import (
    DIRECTION_VOCABULARY,
    RAG_LEVELS,
    RAG_TOP_K,
    RAG_VISUAL_CANDIDATE_K,
    RAG_VISUAL_RERANK_ALPHA,
    RAG_VISUAL_RERANK_ENABLED,
    UI_TYPE_VOCABULARY,
)

_MIN_CROP_PX = 8

_NAME_TO_TYPE = {"Card": "card", "NavBar": "navbar", "Form": "form"}


def format_few_shot(hit: Dict[str, Any]) -> str:
    """Labeled few-shot example for the code-generation prompt."""
    return (f"Here is a similar working component ({hit['component_type']}, {hit['level']} level: "
            f"{hit['description']}). Adapt it to the UIR:\n```jsx\n{hit['code']}\n```")


def component_query_text(component: Dict[str, Any]) -> str:
    """Describe a componentized component as a query, e.g.
    'Card component: card column layout containing image, text block, button'."""
    t = component["template"]
    types = []

    def walk(n):
        for c in n["children"]:
            types.append(c["type"].replace("_", " "))
            walk(c)

    walk(t)
    parts = [f"{component['name']} component: {t['type'].replace('_', ' ')}"]
    if t.get("direction") and t["direction"] != "none":
        parts.append(f"{t['direction']} layout")
    return " ".join(parts) + (f" containing {', '.join(types)}" if types else "")


def crop_node_region(
    image: Optional[np.ndarray],
    bounds: Optional[Mapping[str, Any]],
) -> Optional[np.ndarray]:
    """Crop ``bounds`` (x, y, w, h) from ``image``, clamped and >= 8x8 px."""
    if image is None or not isinstance(bounds, Mapping):
        return None
    arr = np.asarray(image)
    if arr.ndim < 2 or arr.size == 0:
        return None
    if not {"x", "y", "w", "h"} <= set(bounds):
        return None
    try:
        bx = float(bounds["x"])
        by = float(bounds["y"])
        bw = float(bounds["w"])
        bh = float(bounds["h"])
    except (TypeError, ValueError):
        return None
    if bw <= 0 or bh <= 0:
        return None

    img_h, img_w = arr.shape[:2]
    x1 = max(0, int(np.floor(bx)))
    y1 = max(0, int(np.floor(by)))
    x2 = min(img_w, int(np.ceil(bx + bw)))
    y2 = min(img_h, int(np.ceil(by + bh)))
    if (x2 - x1) < _MIN_CROP_PX or (y2 - y1) < _MIN_CROP_PX:
        return None
    return np.ascontiguousarray(arr[y1:y2, x1:x2])


class RAGRetrievalTool:
    def __init__(
        self,
        store,
        top_k: int = RAG_TOP_K,
        min_hits: int = 1,
        *,
        visual_rerank: bool = RAG_VISUAL_RERANK_ENABLED,
        visual_alpha: float = RAG_VISUAL_RERANK_ALPHA,
        visual_candidate_k: int = RAG_VISUAL_CANDIDATE_K,
        clip_encoder: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        thumbnail_embeddings: Optional[Mapping[str, np.ndarray]] = None,
    ):
        self.store, self.top_k, self.min_hits = store, top_k, min_hits
        self.visual_rerank = bool(visual_rerank)
        self.visual_alpha = float(visual_alpha)
        self.visual_candidate_k = int(visual_candidate_k)
        self.clip_encoder = clip_encoder
        if thumbnail_embeddings is not None:
            self.thumbnail_embeddings: Dict[str, np.ndarray] = {
                k: np.asarray(v, dtype=np.float32) for k, v in thumbnail_embeddings.items()
            }
        elif self.visual_rerank:
            from src.codegen.rag.thumbnails import load_thumbnail_embeddings

            self.thumbnail_embeddings = load_thumbnail_embeddings()
        else:
            self.thumbnail_embeddings = {}

    def _encode_crop(self, image_crop: np.ndarray) -> np.ndarray:
        if self.clip_encoder is None:
            from src.codegen.visual_metrics import TorchDeepMetrics

            self.clip_encoder = TorchDeepMetrics().encode_clip_image
        vec = np.asarray(self.clip_encoder(image_crop), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = (vec / norm).astype(np.float32)
        return vec

    def _apply_visual_rerank(
        self,
        hits: List[Dict[str, Any]],
        image_crop: np.ndarray,
    ) -> List[Dict[str, Any]]:
        crop_vec = self._encode_crop(image_crop)
        reranked: List[Dict[str, Any]] = []
        for hit in hits:
            item = dict(hit)
            text_score = float(np.clip(float(item.get("score", 0.0)), 0.0, 1.0))
            thumb_vec = self.thumbnail_embeddings.get(item.get("id", ""))
            if thumb_vec is not None and thumb_vec.shape == crop_vec.shape:
                dot = float(np.dot(crop_vec, thumb_vec))
                vis_score = float(np.clip((dot + 1.0) / 2.0, 0.0, 1.0))
                blended = (1.0 - self.visual_alpha) * text_score + self.visual_alpha * vis_score
                item["text_score"] = round(text_score, 4)
                item["visual_score"] = round(vis_score, 4)
                item["score"] = round(blended, 4)
            else:
                item["text_score"] = round(text_score, 4)
                item["score"] = round(text_score, 4)
            reranked.append(item)
        reranked.sort(key=lambda h: float(h.get("score", 0.0)), reverse=True)
        return reranked

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        level: Optional[str] = None,
        ui_type: Optional[str] = None,
        layout_direction: Optional[str] = None,
        *,
        modality: Optional[str] = None,
        image_crop: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Returns {"match", "filters", "results", "visual_rerank_applied"}."""
        level, ui_type, layout_direction = level or None, ui_type or None, layout_direction or None
        if level is not None and level not in RAG_LEVELS:
            raise ValueError(f"level {level!r} not in {RAG_LEVELS}")
        if ui_type is not None and ui_type not in UI_TYPE_VOCABULARY:
            raise ValueError(f"ui_type {ui_type!r} not in the UIR vocabulary")
        if layout_direction is not None and layout_direction not in DIRECTION_VOCABULARY:
            raise ValueError(f"layout_direction {layout_direction!r} not in {DIRECTION_VOCABULARY}")

        k = top_k or self.top_k
        crop_valid = (
            image_crop is not None
            and getattr(image_crop, "ndim", 0) >= 2
            and image_crop.shape[0] >= _MIN_CROP_PX
            and image_crop.shape[1] >= _MIN_CROP_PX
        )
        should_rerank = bool(
            self.visual_rerank
            and modality == "screenshot"
            and crop_valid
            and self.thumbnail_embeddings
        )
        fetch_k = max(k, self.visual_candidate_k) if should_rerank else k

        strict = {"level": level, "component_type": ui_type, "layout_direction": layout_direction}
        stages = [("exact", strict)]
        if ui_type or layout_direction:
            stages.append(("level_only" if level else "unfiltered", {"level": level}))
        for match, f in stages:
            hits = self.store.query(query, k=fetch_k, **f)
            if len(hits) >= self.min_hits:
                if should_rerank:
                    hits = self._apply_visual_rerank(hits, image_crop)
                hits = hits[:k]
                for h in hits:
                    h["match"], h["few_shot"] = match, format_few_shot(h)
                return {
                    "match": match,
                    "filters": {a: b for a, b in f.items() if b},
                    "results": hits,
                    "visual_rerank_applied": should_rerank,
                }
        return {
            "match": "none",
            "filters": {a: b for a, b in strict.items() if b},
            "results": [],
            "visual_rerank_applied": False,
        }

    def __call__(
        self,
        query: str,
        top_k: Optional[int] = None,
        level: Optional[str] = None,
        ui_type: Optional[str] = None,
        layout_direction: Optional[str] = None,
        *,
        modality: Optional[str] = None,
        image_crop: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        return self.retrieve(
            query,
            top_k,
            level,
            ui_type,
            layout_direction,
            modality=modality,
            image_crop=image_crop,
        )["results"]

    def retrieve_for_component(
        self,
        component: Dict[str, Any],
        top_k: Optional[int] = None,
        *,
        modality: Optional[str] = None,
        image_crop: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """component: one entry of componentize(...)['components']. Level 'component', filtered by its type;
        its layout direction is part of the query text, not a hard filter."""
        t = component["template"]
        ui_type = t["type"] if t["type"] != "container" else _NAME_TO_TYPE.get(component["name"], "container")
        return self.retrieve(
            component_query_text(component),
            top_k,
            "component",
            ui_type,
            modality=modality,
            image_crop=image_crop,
        )


_default_tool: Optional[RAGRetrievalTool] = None


def set_default_tool(tool: Optional[RAGRetrievalTool]) -> None:
    global _default_tool
    _default_tool = tool


def rag_retrieval_tool(query: str, top_k: int = 3, level: str = "", ui_type: str = "",
                       layout_direction: str = "") -> List[dict]:
    """Retrieve the top_k most similar working UI component patterns (JSX + Tailwind) for a query.

    Optional filters: level (page_shell|section|component), ui_type (UIR type such as button or card),
    layout_direction (row|column|grid|none). Each result carries `code` and a labeled `few_shot` example.
    """
    global _default_tool
    if _default_tool is None:  # lazy: opens the default persistent store with the default embedder
        from src.codegen.rag.embeddings import get_embedder
        from src.codegen.rag.store import PatternStore
        _default_tool = RAGRetrievalTool(PatternStore(embedder=get_embedder()))
    return _default_tool(query, top_k, level, ui_type, layout_direction)
