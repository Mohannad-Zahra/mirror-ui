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

## Which nodes get their own component

Not every node deserves a model call. On the `login_form` example the tree has 23 nodes but only
**10** are generated:

| node | its own component? | why |
| --- | --- | --- |
| `root_page`, `top_header`, `auth_section`, `login_card`, `login_form`, ... | ✅ | they have children — they are the structure |
| a node named by componentization (`ISSUE-029`) or flagged `repeated_pattern` | ✅ | it is reused, so it must be a component |
| `email_input`, `brand_logo`, `remember_checkbox`, `signup_link`, ... (13 leaves) | ❌ | the parent writes them inline |

A leaf is two lines of JSX. Giving each one its own call and its own `Button2.jsx` costs ~20 s per
leaf on the laptop profile, and small models write worse code for tiny isolated fragments. Knobs:

```python
await generate_tree(root, chat_for_role, split_leaves=True)   # every node own component (23 calls)
await generate_tree(root, chat_for_role, max_depth=2)         # nothing below depth 2 is split
await generate_tree(root, chat_for_role, component_entries=componentize(doc))  # named components win
```

`componentize()` output always wins: a repeated pattern stays a component even when it is a leaf.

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

result.files            # {"src/App.jsx": ..., "src/components/CardA.jsx": ...}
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

1. adds one import per **successfully generated** child, after the last existing import —
   skipping duplicates and handling multi-line imports (`import {\n  useState,\n} from "react";`),
   where inserting after the first line would break the file. The path is computed from the
   parent's own location (`src/App.jsx` imports `./components/X`, a component imports `./X`);
2. never imports a component whose generation failed, and never assembles a parent that failed
   (its children are still generated, just not linked);
3. records `unreferenced`: children that were imported but that the shell's JSX never uses. An
   import is not usage — that is the signal loop #1 needs to retry a dropped section;
4. never guesses the default export — `ensure_default_export()` runs on **every** generated file,
   including leaves that are never assembled, and always points the export at an identifier the
   file actually declares: the planned name when it is there, otherwise the first component the
   reply declares (`const SiteHeader = () => ...` → `export default SiteHeader;`). A bare
   `export default App;` whose `App` the file never declares is repointed the same way. A
   declaration (`export default function Whatever() {}`) is left alone;
5. guarantees **no orphans**: `App.jsx` reaches every generated file through imports, directly or
   via its children (acceptance criterion 3). If a component ends up unreachable — because its
   parent failed, for instance — a direct import is added to `App.jsx` and a warning is recorded.

The prompt names the component too — `Write the component \`CardsSection\` for the UIR node
\`cards_section\` ... Name the function \`CardsSection\` and end the file with
\`export default CardsSection;\`` — so the rename-then-forget case is rare before the repair above
has to run.

## Prompt consistency

The shell is told "your children are generated separately, do not re-implement them", so the UIR
in its prompt must agree: split children appear as `{id, type, component_name}` references with
**no subtree**, while inline leaves keep their full text and styling. Showing a split child's
markup while asking the model not to write it is how you get duplicated sections.

## Layout

```
src/App.jsx                 the page shell — always a component named `App`
src/components/CardA.jsx    everything else
```

The standard Vite layout: nothing is written at the repository root, and the file name and the
component name agree — `src/App.jsx` contains `function App()` and `export default App;`, not a
root component called `Container` after its UIR type. A componentization entry that names the root
itself wins over that default. `ISSUE-039`'s render step consumes this directory as-is.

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
- RAG retrieval runs in a worker thread (`asyncio.to_thread`): embedding a query is synchronous and
  would otherwise stall the sibling calls in the same wave.
- `naming.py` still bypasses the router (known gap, see `docs/guides/serving_profiles.md`).
