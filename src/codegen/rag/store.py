"""
ISSUE-030: pattern corpus loading and persistent ChromaDB store.

Corpus: Markdown files in src/codegen/rag/corpus/, each with flat frontmatter
(id, level, component_type, layout_direction, parent_id, description) and one fenced JSX block.
Stored metadata per pattern: level, component_type (also as ui_type, the name the spec filters on),
layout_direction ("none" if absent), parent_id ("" if absent), description,
tailwind_classes (space-separated, extracted from the JSX), source_file (repo-relative path).
The embedded text is the description. The store remembers its embedder and refuses a different one.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from configs.config import (DIRECTION_VOCABULARY, RAG_COLLECTION, RAG_LEVELS, RAG_PERSIST_DIR,
                            UI_TYPE_VOCABULARY)

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
DEFAULT_PERSIST_DIR = REPO_ROOT / RAG_PERSIST_DIR

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.S)
_CODE = re.compile(r"```(?:jsx|tsx|js)?[ \t]*\n(.*?)\n```", re.S)
_CLASS_ATTR = re.compile(r'className=(?:"([^"]*)"|\{`([^`]*)`\})')


class EmbedderMismatch(RuntimeError):
    pass


def extract_tailwind_classes(code: str) -> str:
    """Sorted, de-duplicated class tokens from className attributes (incl. literals inside ${...})."""
    chunks = []
    for plain, template in _CLASS_ATTR.findall(code):
        chunks.append(plain)
        if template:
            chunks += re.findall(r'"([^"]*)"', template)
            chunks.append(re.sub(r"\$\{[^}]*\}", " ", template))
    toks = {t for c in chunks for t in c.split() if re.fullmatch(r"[A-Za-z0-9:/\-\[\].%!#_]+", t)}
    return " ".join(sorted(toks))


def parse_pattern(path) -> Dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    m = _FRONTMATTER.match(text)
    if not m:
        raise ValueError(f"{path.name}: missing frontmatter")
    meta = {}
    for line in m.group(1).split("\n"):
        if line.strip():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    code = _CODE.search(m.group(2))
    if not code:
        raise ValueError(f"{path.name}: no fenced JSX code block")
    try:
        source = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        source = path.as_posix()
    return {"id": meta.get("id", ""), "level": meta.get("level", ""), "component_type": meta.get("component_type", ""),
            "layout_direction": meta.get("layout_direction") or "none", "parent_id": meta.get("parent_id", ""),
            "description": meta.get("description", ""), "code": code.group(1),
            "tailwind_classes": extract_tailwind_classes(code.group(1)), "source_file": source}


def load_corpus(corpus_dir=CORPUS_DIR) -> List[Dict[str, Any]]:
    patterns = [parse_pattern(p) for p in sorted(Path(corpus_dir).glob("*.md"))]
    check_patterns(patterns)
    return patterns


def check_patterns(patterns: List[Dict[str, Any]]) -> None:
    ids = [p["id"] for p in patterns]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate pattern ids: {dup}")
    for p in patterns:
        bad = [name for name, ok in (
            ("id", bool(p["id"])),
            ("level", p["level"] in RAG_LEVELS),
            ("component_type", p["component_type"] in UI_TYPE_VOCABULARY),
            ("layout_direction", p["layout_direction"] in DIRECTION_VOCABULARY),
            ("parent_id", not p["parent_id"] or p["parent_id"] in ids),
            ("description", bool(p["description"].strip())),
            ("code", bool(p["code"].strip()))) if not ok]
        if bad:
            raise ValueError(f"pattern {p['id']!r} ({p['source_file']}): invalid {bad}")


class PatternStore:
    def __init__(self, persist_dir=DEFAULT_PERSIST_DIR, embedder=None):
        if embedder is None:
            from src.codegen.rag.embeddings import get_embedder
            embedder = get_embedder()
        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=str(persist_dir), settings=Settings(anonymized_telemetry=False))
        self._col = self._open()

    def _open(self):
        col = self._client.get_or_create_collection(
            RAG_COLLECTION, embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedder": self.embedder.name})
        built_with = (col.metadata or {}).get("embedder")
        if col.count() and built_with != self.embedder.name:
            raise EmbedderMismatch(f"store was built with {built_with!r}, opened with {self.embedder.name!r}; "
                                   "re-ingest with --reset or use the same embedder")
        return col

    def build(self, patterns: Optional[List[Dict[str, Any]]] = None, reset: bool = False) -> int:
        """Embed descriptions and upsert (safe to re-run). Returns the pattern count."""
        patterns = load_corpus() if patterns is None else patterns
        check_patterns(patterns)
        if reset:
            self._client.delete_collection(RAG_COLLECTION)
            self._col = self._open()
        self._col.upsert(
            ids=[p["id"] for p in patterns],
            embeddings=self.embedder.embed_documents([p["description"] for p in patterns]),
            documents=[p["code"] for p in patterns],
            metadatas=[{"level": p["level"], "component_type": p["component_type"], "ui_type": p["component_type"],
                        "layout_direction": p["layout_direction"], "parent_id": p["parent_id"],
                        "description": p["description"], "tailwind_classes": p["tailwind_classes"],
                        "source_file": p["source_file"]} for p in patterns])
        return self._col.count()

    def count(self) -> int:
        return self._col.count()

    def all(self) -> List[Dict[str, Any]]:
        r = self._col.get(include=["metadatas", "documents"])
        return [{"id": i, "code": d, **m} for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]

    def query(self, text: str, k: int = 3, level=None, component_type=None, layout_direction=None):
        """Top-k by cosine similarity among patterns matching every non-None filter."""
        conds = [{key: v} for key, v in (("level", level), ("component_type", component_type),
                                         ("layout_direction", layout_direction)) if v is not None]
        where = None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}
        if not self._col.count():
            return []
        r = self._col.query(query_embeddings=self.embedder.embed_query([text]), n_results=k, where=where,
                            include=["documents", "metadatas", "distances"])
        return [{"id": i, "score": round(1 - d, 4), "code": c, **m}
                for i, c, m, d in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
