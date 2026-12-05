"""
ISSUE-030 ingestion script: embed every pattern in src/codegen/rag/corpus/ and store it in ChromaDB.

  python -m src.codegen.rag.ingest                       # default embedder (configs.config.RAG_EMBEDDER_DEFAULT)
  python -m src.codegen.rag.ingest --embedder hash       # offline smoke run
  python -m src.codegen.rag.ingest --reset               # wipe and rebuild
"""

import argparse

from src.codegen.rag.embeddings import get_embedder
from src.codegen.rag.store import DEFAULT_PERSIST_DIR, PatternStore


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", help="qwen3-0.6b (default) | qwen3-4b | qwen3-8b | st:<model> | hash")
    ap.add_argument("--persist-dir", default=str(DEFAULT_PERSIST_DIR))
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args(argv)
    store = PatternStore(a.persist_dir, get_embedder(a.embedder))
    n = store.build(reset=a.reset)
    print(f"embedder: {store.embedder.name}\nstore   : {a.persist_dir}\npatterns: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
