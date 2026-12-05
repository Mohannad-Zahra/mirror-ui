"""
ISSUE-029: optional LLM namer for ComponentizationAgent (vLLM guided JSON decoding).

vllm_namer(base_url, model) returns a namer(node, signature) -> Optional[str] for
componentize(doc, namer=...). It posts to an OpenAI-compatible vLLM server
(<base_url>/chat/completions) with a JSON schema in `guided_json`. Any failure (server down, bad
JSON, invalid name) returns None, so componentization falls back to Person 1's suggested name and
then the heuristic: a naming problem never stops the pipeline.
The guided-decoding request field differs across vLLM versions; adjust GUIDED_FIELD if needed.
"""

import json
import re
import urllib.request
from typing import Callable, Optional

NAMING_SCHEMA = {
    "type": "object",
    "properties": {"component_name": {"type": "string", "pattern": "^[A-Z][A-Za-z0-9]*$"}},
    "required": ["component_name"],
}
GUIDED_FIELD = "guided_json"
_SYSTEM = ("You name reusable React components. Reply with JSON only: "
           '{"component_name": "<PascalCase name>"}. Prefer names like ProductCard, NavBar, Form.')


def _texts(node, limit=8):
    out, stack = [], [node]
    while stack and len(out) < limit:
        n = stack.pop(0)
        if n.get("text"):
            out.append(n["text"])
        stack.extend(n.get("children") or [])
    return out


def vllm_namer(base_url: str, model: str, timeout: float = 30.0, suggested: bool = True) -> Callable:
    def namer(node, signature) -> Optional[str]:
        hint = (node.get("repeated_pattern") or {}).get("suggested_component_name") if suggested else None
        user = f"Structure: {signature}\nSample texts: {_texts(node)}\n" + (f"Suggested name: {hint}\n" if hint else "")
        body = {"model": model, "temperature": 0, GUIDED_FIELD: NAMING_SCHEMA,
                "messages": [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                name = json.loads(json.loads(r.read())["choices"][0]["message"]["content"])["component_name"]
        except Exception:
            return None
        return name if isinstance(name, str) and re.fullmatch(r"[A-Z][A-Za-z0-9]*", name) else None

    return namer
