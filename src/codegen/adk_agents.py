"""
Google ADK wrappers for the Pipeline 2 components (requires `google-adk`, see requirements-codegen.txt).

IngestionAgent       ISSUE-028: custom agent (no LLM); stores the validated UIR in session state.
subtree_hash_tool    ISSUE-029: FunctionTool around verify_repeated_patterns.
rag_retrieval_tool   ISSUE-031: FunctionTool around the retrieval function.
"""

import json
from typing import AsyncGenerator, Optional

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.adk.tools import FunctionTool

from src.codegen.componentization import verify_repeated_patterns
from src.codegen.ingestion import UIRValidationError, ingest_ui_tree
from src.codegen.rag.retrieval import rag_retrieval_tool as _rag_retrieval_function

STATE_UI_TREE = "ui_tree"
STATE_UI_TREE_PATH = "ui_tree_path"


class IngestionAgent(BaseAgent):
    """Reads ui_tree.json (constructor `ui_tree_path`, or session state 'ui_tree_path'), validates it,
    and stores it in session state under 'ui_tree'. On failure it emits an error Event
    (error_code + error_message, escalate=True) and stores nothing."""

    name: str = "IngestionAgent"
    description: str = "Validates ui_tree.json against the UIR v1.0.0 schema and loads it into session state."
    ui_tree_path: Optional[str] = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        path = self.ui_tree_path or ctx.session.state.get(STATE_UI_TREE_PATH)
        try:
            if not path:
                raise ValueError("no ui_tree_path given (constructor argument or session state)")
            doc = ingest_ui_tree(path)
        except UIRValidationError as e:
            yield Event(author=self.name, error_code="UIR_VALIDATION_FAILED",
                        error_message=json.dumps([v.to_dict() for v in e.violations]),
                        actions=EventActions(escalate=True))
            return
        except Exception as e:  # hard failures: missing file, unreadable path, ...
            yield Event(author=self.name, error_code="INGESTION_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        yield Event(author=self.name, actions=EventActions(state_delta={STATE_UI_TREE: doc}))


subtree_hash_tool = FunctionTool(func=verify_repeated_patterns)
rag_retrieval_function_tool = FunctionTool(func=_rag_retrieval_function)
