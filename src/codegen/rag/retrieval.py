"""
ISSUE-031: RAGRetrievalTool (hierarchical retrieval) and its ADK-friendly function wrapper.

RAGRetrievalTool(query, top_k=3) -> List[dict]: embeds the query, queries ChromaDB, returns the top-k
patterns (id, score, level, component_type, layout_direction, description, tailwind_classes, source_file,
code, match, few_shot). With no filters it searches the whole corpus. With level / ui_type /
layout_direction given, only matching patterns are returned; if those strict filters match nothing it
falls back to the same level (or the whole corpus when no level was given) and says so in `match`:
"exact" | "level_only" | "unfiltered". Unknown level / type / direction raise ValueError.
"""

from typing import Any, Dict, List, Optional

from configs.config import DIRECTION_VOCABULARY, RAG_LEVELS, RAG_TOP_K, UI_TYPE_VOCABULARY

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


class RAGRetrievalTool:
    def __init__(self, store, top_k: int = RAG_TOP_K, min_hits: int = 1):
        self.store, self.top_k, self.min_hits = store, top_k, min_hits

    def retrieve(self, query: str, top_k: Optional[int] = None, level: Optional[str] = None,
                 ui_type: Optional[str] = None, layout_direction: Optional[str] = None) -> Dict[str, Any]:
        """Returns {"match", "filters", "results"}; see the module docstring."""
        level, ui_type, layout_direction = level or None, ui_type or None, layout_direction or None
        if level is not None and level not in RAG_LEVELS:
            raise ValueError(f"level {level!r} not in {RAG_LEVELS}")
        if ui_type is not None and ui_type not in UI_TYPE_VOCABULARY:
            raise ValueError(f"ui_type {ui_type!r} not in the UIR vocabulary")
        if layout_direction is not None and layout_direction not in DIRECTION_VOCABULARY:
            raise ValueError(f"layout_direction {layout_direction!r} not in {DIRECTION_VOCABULARY}")
        k = top_k or self.top_k
        strict = {"level": level, "component_type": ui_type, "layout_direction": layout_direction}
        stages = [("exact", strict)]
        if ui_type or layout_direction:
            stages.append(("level_only" if level else "unfiltered", {"level": level}))
        for match, f in stages:
            hits = self.store.query(query, k=k, **f)
            if len(hits) >= self.min_hits:
                for h in hits:
                    h["match"], h["few_shot"] = match, format_few_shot(h)
                return {"match": match, "filters": {a: b for a, b in f.items() if b}, "results": hits}
        return {"match": "none", "filters": {a: b for a, b in strict.items() if b}, "results": []}

    def __call__(self, query: str, top_k: Optional[int] = None, level: Optional[str] = None,
                 ui_type: Optional[str] = None, layout_direction: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.retrieve(query, top_k, level, ui_type, layout_direction)["results"]

    def retrieve_for_component(self, component: Dict[str, Any], top_k: Optional[int] = None) -> Dict[str, Any]:
        """component: one entry of componentize(...)['components']. Level 'component', filtered by its type;
        its layout direction is part of the query text, not a hard filter."""
        t = component["template"]
        ui_type = t["type"] if t["type"] != "container" else _NAME_TO_TYPE.get(component["name"], "container")
        return self.retrieve(component_query_text(component), top_k, "component", ui_type)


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
