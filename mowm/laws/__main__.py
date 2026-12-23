# mowm/laws/__main__.py
"""The law checks over JSON, for a host in another environment (CubbyLLM order 0145).

    python -m mowm.laws  <  {"text": ..., "facts": {key: [value, source]}, "body": "Earth"}

One request a line on stdin, one verdict a line on stdout: ``{"verdict", "body", "need", "laws":
[{law, status, axiom, numbers, need, fix, sources}]}``. A line that does not parse answers
``{"error": ...}``; nothing else is printed. Imports only ``mowm.laws`` (no GPU stack).
"""

from __future__ import annotations

import dataclasses
import json
import sys

from mowm.laws.checks import check


def answer(req: dict) -> dict:
    facts = req.get("facts")
    facts = {k: tuple(v) for k, v in facts.items()} if facts is not None else None
    r = check(req["text"], facts, req.get("body") or "Earth", req.get("reading"))  # a reader's roles, if given
    return {**r, "laws": [dataclasses.asdict(v) for v in r["laws"]]}


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")  # the pipe is UTF-8 whatever the console's code page
    sys.stdout.reconfigure(encoding="utf-8")
    for raw in sys.stdin:
        if not raw.strip():
            continue
        try:
            out = answer(json.loads(raw))
        except Exception as e:  # noqa: BLE001 -- a code, never a default verdict
            out = {"error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
