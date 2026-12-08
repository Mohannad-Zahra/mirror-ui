# Fan-out / fan-in code generation (ISSUE-034)

`src/codegen/fanout.py` turns one UIR tree into a set of JSX files by walking it **top-down**:
the page shell is generated first, then every node whose parent is already generated is dispatched
in the same **wave**, siblings in parallel, and the results are assembled back into the parents.

```
wave 0   root_page            (codegen_shell)
wave 1   top_header  auth_section  ...
wave 2   brand_nav  signup_link  login_card  ...
```

A node is never scheduled before its parent, because each call gets its parent's generated JSX as
context — that is what makes a child fit inside the markup it is rendered into.

## Usage

```python
from src.codegen.fanout import generate_tree
from src.codegen.llm_client import LLMRouter, chat_for
from configs.profiles import get_profile

router = LLMRouter(get_profile("laptop"))
result = await generate_tree(
    ui_tree["root"],
    chat_for_role=lambda role: chat_for(router, role),   # ISSUE-032 routing
    rag_examples=lambda node: rag_retrieval_tool(node["type"]),   # ISSUE-031, optional
    max_concurrency=3,
)

result.files            # {"App.jsx": ..., "src/components/CardA.jsx": ...}
result.node_code        # node_id -> JSX (session state key "node_code")
result.component_names  # node_id -> "CardA"     ("component_names")
result.parent_of        # node_id -> parent id   ("parent_of")
result.failures         # node_id -> "ExceptionName: message"
result.warnings         # assembly problems worth reading in the logs
```

`generate_tree(..., state=session_state)` also writes the three maps into an existing ADK session
state, which is what `CodeGenFanOutAgent` does.

## Assembly rules

The shell must reference its children as `<ComponentName />`; the prompt tells it to and lists
them under `## Children (generated separately)`. `FileAssemblyTool` then:

1. adds one import per **successfully generated** child, after the last existing import, skipping
   duplicates — the path is computed from the parent's own location (`App.jsx` imports
   `./src/components/X`, a component imports `./X`);
2. never imports a component whose generation failed, and never assembles a parent that failed
   (its children are still generated, just not linked);
3. records `unreferenced`: children that were imported but that the shell's JSX never uses. An
   import is not usage — that is the signal loop #1 needs to retry a dropped section;
4. guarantees **no orphans**: `App.jsx` reaches every generated file through imports, directly or
   via its children (acceptance criterion 3). If a component ends up unreachable — because its
   parent failed, for instance — a direct import is added to `App.jsx` and a warning is recorded.

## Concurrency

| profile | default cap | why |
| --- | --- | --- |
| `laptop` | 3 | one 3B model behind one Ollama process on 4 GB VRAM; more parallel requests only add latency and risk an OOM |
| `benchmark` | 3 | raise it with `MIRROR_UI_CODEGEN_CONCURRENCY` (vLLM continuous batching handles 8+ well) |

The cap is per wave, not per page. `max_concurrency` is passed explicitly by the pipeline; the env
var is the default.

## Failures

One failing sibling does not sink the page: the node is recorded in `failures`, its parent is
assembled without it, and generation continues — loop #1 (ISSUE-035/036) is the right place to
retry a missing component, with the error message in hand. `strict=True` raises the first failure
instead, which is what the tests use for the error path.

## Not done here

- No Babel gate in this module: validation is loop #1's job (`tools/babel_validate.js`).
- No retries: a retry policy belongs with the repair loop, so failures are surfaced, not hidden.
- `naming.py` still bypasses the router (known gap, see `docs/serving_profiles.md`).
