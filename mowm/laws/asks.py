# mowm/laws/asks.py
"""What an "asks" names (CubbyLLM 0145, step 2; Cowork, 2026-12-23, 15:24: "a missing value is asked for by
name"). Each law that lacks a value asks for it as that value of that thing, the thing named as the request
names it: "what the hook is rated for", "the drone's lift, in newtons", "the heater's power". The names are the
request's own words; nothing here supplies a value.
"""
from __future__ import annotations

import re

_FLIER = (r"drones?|balloons?|ballons?|jetpacks?|aircraft|planes?|avions?|helicopters?|hélicoptères?|airships?|"
          r"dirigeables?|gliders?|planeurs?|rockets?|fusées?|kites?|cerfs?-volants?")
_MADE = (r"bridges?|ponts?|shel(?:f|ves)|étagères?|platforms?|plateformes?|tables?|chairs?|chaises?|benches|bancs?|"
         r"swings?|balançoires?|ladders?|échelles?|decks?|terrasses?|balcon(?:y|ies|s)?|floors?|planchers?|"
         r"lifts?|elevators?|ascenseurs?|hammocks?|hamacs?|towers?|tours?|frames?|cadres?|racks?|stands?|"
         r"trailers?|remorques?|carts?|chariots?|tree ?houses?|cabanes?|stools?|tabourets?|beds?|lits?")


def _name(m: re.Match) -> str:
    w = m.group(1).lower()
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 4 else w


def support_need(text: str, holders: str, negated: re.Pattern) -> str:
    """The support law's missing value: the holder's rating, or a flier's lift, named as the request names it."""
    t = negated.sub(" ", text)
    m = re.search(r"\b(" + holders + r")\b", t, re.I)
    if m:
        return f"what the {_name(m)} is rated for"
    m = re.search(r"\b(" + _FLIER + r")\b", t, re.I)
    if m:
        return f"the {_name(m)}'s lift (thrust), in newtons"
    m = re.search(r"\b(" + _MADE + r")\b", t, re.I)
    if m:
        return f"what the {_name(m)} is rated for (the load it can hold)"
    return "what holds it up, and what it is rated for"


def device(text: str, nouns: str, default: str) -> str:
    """The first device the request names, as it names it ("the heater"), else ``default``."""
    m = re.search(r"\b(" + nouns + r")\b", text, re.I)
    return _name(m) if m else default
