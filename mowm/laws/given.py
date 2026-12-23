# mowm/laws/given.py
"""A reader's roles, given to the guard instead of read by its rules (CubbyLLM 0145's request-reading bench; Cowork,
2026-12-23, 17:40: the 1B's row goes through the same guard as the rules).

``check(text, reading=...)`` takes ``{"quantities": [{"text", "role", "owner", "count"}], "aside": [{"kind",
"text"}]}``. The guard's own number reader still finds the quantities (their values and units are the guard's,
never the reader's); the given reading only says what each one is:

- a quantity the reading gives a role keeps that role, owner and count;
- a quantity the reading leaves out, or gives no role, is unread, and the reply names it;
- the reading's aside items are said as not part of the check.

Guard rule 1 (``attest``) then runs on the given roles as on the rules' own, and so does rule 2: a reader is never
trusted further than the sentence attests. Wired: ``reckon.check`` imports it.
"""
from __future__ import annotations

import re


def _key(t: str) -> str:
    return re.sub(r"[\s\u00a0\u202f]+", " ", t).strip().lower()


def apply(rd, reading: dict) -> None:
    """Replaces the rules' roles in ``rd`` by ``reading``'s."""
    given = {_key(q["text"]): q for q in reading.get("quantities") or []}
    rd.aside = [{"kind": a.get("kind", ""), "text": a["text"]} for a in reading.get("aside") or []]
    aside = {_key(a["text"]) for a in rd.aside}
    rd.unread = []
    for x in rd.roles:
        g = given.get(_key(x.q.text))
        if g and g.get("role"):
            x.role, x.owner, x.count = g["role"], g.get("owner", ""), int(g.get("count") or 1)
        else:
            x.role, x.owner, x.count = "", "", 1
            if _key(x.q.text) not in aside:
                rd.unread.append(x.q.text)
    known = {_key(x.q.text) for x in rd.roles}
    rd.unread += [q["text"] for k, q in given.items() if k not in known and not q.get("role") and k not in aside]
