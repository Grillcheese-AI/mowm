# mowm/laws/aside.py
"""What a make request says that enters no law: read, said back as "not part of the check", and so not blocking
"holds" (CubbyLLM 0145; Cowork, 2026-12-23, 16:19: "yes, as a closed list written now").

Only these:
- a position or height where nothing falls or is lifted ("3 m above the street"; in a request that lifts or drops
  the thing, its height is the energy law's and is not on the list);
- a date or a time of day ("on 3 May 2024", "at 5 pm", "à 17 h");
- a price ("$40", "300 €");
- a count of things that carry no load ("for 12 guests"), only in a clause with no load, rating or lift.
Anything else unread still blocks "holds".

Also here: how many loads a mass is said of ("three crates of 50 kg"), and the count words beside a load that were
not read with it (they block "holds", as any unread number does). Used by ``roles.roles``.
"""
from __future__ import annotations

import re

DROPV = re.compile(r"\b(drop|drops|dropped|fall|falls|falling|lâche\w*|tombe\w*|chute)\b", re.I)
_MONTHS = (r"january|february|march|april|may|june|july|august|september|october|november|december|janvier|"
           r"février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre")
_ASIDE = (
    ("date", re.compile(r"\b\d{1,2}(?:st|nd|rd|th|er)?\s+(?:" + _MONTHS + r")(?:\s+\d{4})?\b|\b(?:" + _MONTHS +
                        r")\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b|\b(?:in|en|on|le|since|depuis|by|"
                        r"until|jusqu'en)\s+(?:1[5-9]|20)\d\d\b", re.I)),
    ("time of day", re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)|\b\d{1,2}\s?h\s?\d{2}\b|"
                               r"\b(?:at|à|vers|by|before|after|avant|après)\s+\d{1,2}(?::\d{2}|\s?h\b|\s?o'clock)",
                               re.I)),
    ("price", re.compile(r"[$€£]\s?\d[\d,. \u202f]*|\b\d[\d,. \u202f]*\s?(?:\$|€|£|dollars?|euros?|CAD|USD|EUR)\b",
                         re.I)),
)
_CW = (r"two|three|four|five|six|seven|eight|nine|ten|twelve|dozen|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|"
       r"douze|\d+")
_CN = {"seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "dozen": 12, "sept": 7, "huit": 8, "neuf": 9,
       "dix": 10, "douze": 12}


def _n(w: str, counts: dict) -> int:
    return int(w) if w.isdigit() else counts.get(w, _CN.get(w, 1))


def load_count(before: str, after: str, A: str, counts: dict) -> int:
    """How many loads of this mass: "three crates of 50 kg", "three 50 kg crates", "4 sacs de 20 kg"."""
    m = re.search(r"\b(" + _CW + r")\s+" + A + r"+\s+(?:of|de|d'|d’)\s*$", before) or \
        re.search(r"\b(" + _CW + r")\s+$", before)
    return _n(m.group(1), counts) if m else 1


def mark(text: str, low: str, r, spans: list, A: str) -> None:
    """Marks a load's count word as read, a duration said "at" as a time of day, and the closed list's dates, times
    and prices (``r.aside``), adding their spans so they are not read again as bare numbers."""
    for x in r.roles:  # a count read with a load: its word is read too
        if x.role == "load" and x.count > 1:
            m = re.search(r"\b(" + _CW + r")\s+(?:" + A + r"+\s+(?:of|de|d'|d’)\s*)?$", low[max(0, x.at - 30):x.at])
            if m:
                spans.append((max(0, x.at - 30) + m.start(1), x.at))
    for x in r.roles:
        if x.role == "duration" and re.search(r"\b(at|à|vers|before|after|avant|après)\s*$", low[max(0, x.at - 8):x.at]):
            x.role = ""  # a time of day, not a duration
            r.aside.append({"kind": "time of day", "text": x.q.text})
    for kind, rx in _ASIDE:
        for m in rx.finditer(text):
            if not any(x < m.end() and m.start() < y for x, y in spans) and \
                    not any(a["text"] in m.group(0) for a in r.aside):
                r.aside.append({"kind": kind, "text": m.group(0).strip().rstrip(".,;")})
                spans.append((m.start(), m.end()))


def bare_count(text: str, low: str, a: int, b: int, r) -> bool:
    """A bare number followed by a noun, in a clause with no load, rating, lift or body: a count of things that
    carry no load ("for 12 guests"). Adds it to ``r.aside``."""
    m_text = text[a:b]
    noun = re.match(r"\s+(?:[a-zàâçéèêëîïôûùüÿ'-]+\s+){0,1}[a-zàâçéèêëîïôûùüÿ'-]{3,}", low[b:])
    lo_c = max([e.end() for e in re.finditer(r"[;:?!]|\.(?=\s|$)", text[:a])] + [0])
    e_c = re.search(r"[;:?!]|\.(?=\s|$)", text[b:])
    hi_c = b + e_c.start() if e_c else len(text)
    loaded = any(lo_c <= x.at < hi_c and x.role in ("load", "rating", "lift", "body") for x in r.roles)
    if noun and not loaded:
        r.aside.append({"kind": "count", "text": (m_text + noun.group(0)).strip()})
        return True
    return False


def count_words(low: str, r, spans: list, A: str, holders: str) -> list[str]:
    """Count words ("two boxes") beside a load or rating that were not read with any number: unread."""
    out = []
    for m in re.finditer(r"\b(" + _CW.replace("|\\d+", "") + r")\s+" + A + r"{3,}", low):
        if re.match(r"\s*(?:" + A + r"+\s+){0,2}?(?:" + holders + r")\b",
                    low[m.start(1) + len(m.group(1)):]):
            continue  # holders or members ("two cables rated 1 kN each"): read with their rating
        if not any(x <= m.start() < y for x, y in spans) and \
                any(x.role in ("load", "rating", "lift") for x in r.roles):
            out.append(m.group(0))  # a count word beside a load, not read with it: it blocks "holds"
    return out
