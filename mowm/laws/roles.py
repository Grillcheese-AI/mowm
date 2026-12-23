# mowm/laws/roles.py
"""What each number in a make request is said to be (CubbyLLM 0145, step 2: role reading).

Cowork, 2026-12-23, 15:24: "read by what a number is said to be (a rating, a load, in, out, each, total), in both
languages"; "a cue word never decides by itself: it needs the reading around it". So a role is read from three
things together: the number's dimension (from its unit), the words around it in its own clause, and what it is
said of (its owner: a hook, a wire, a battery). A cue that fits no dimension gives no role; a number given no role
is ``unread``, and the checks' guard (``reckon.check``) never says "holds" while one is.

Roles (``Role.role``):
- mass: ``load`` (what must be held, moved or lifted), ``rating`` (what a holder is rated for), ``body`` (the mass
  of something that travels);
- force: ``lift`` (thrust or lift), ``rating`` (a holder's; ``count`` > 1 for "two of 150 N each"), ``load``;
- length: ``diameter`` and ``section`` (a member's), ``member length``, ``lift height``, ``distance``, ``position``
  (a height where nothing falls or is lifted: on ``aside``'s closed list);

- time: ``duration``; power: ``power`` (its owner says whether it gives or takes, ``energy_graph`` below);
- energy: ``energy in``, ``store`` (a battery's), ``specific heat`` (per kg per °C), ``energy``;
- voltage, charge, current, flow, volume, area, speed: ``supply voltage`` / ``battery voltage``, ``battery charge``,
  ``fuse rating`` / ``current``, ``flow rating`` / ``flow``, ``gas volume`` / ``water amount``, ``section``,
  ``speed``.

What is read but enters no law (dates, times of day, prices, counts of things that carry no load) is
``Reading.aside``, by the closed list in ``mowm/laws/aside.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from mowm.laws import aside as AS
from mowm.laws.quantities import Quantity, read

_A = r"[\wàâçéèêëîïôûùüÿœ'’-]"
MEMBER = (r"wires?|ropes?|cables?|rods?|bars?|posts?|sticks?|chains?|strands?|threads?|columns?|struts?|"
          r"fils?|câbles?|cordes?|tiges?|barres?|poteaux|poteau|chaînes?|colonnes?|brins?|bâtons?")
HOLDER = (r"hooks?|cranes?|winch(?:es)?|shel(?:f|ves)|supports?|brackets?|hangers?|hoists?|jacks?|beams?|ropes?|"
          r"cables?|chains?|slings?|crochets?|grues?|treuils?|étagères?|palans?|crics?|poutres?|cordes?|câbles?|"
          r"chaînes?|élingues?")
SOURCE = (r"solar panels?|panels?|motors?|generators?|dynamos?|batter(?:y|ies)|waterwheels?|water wheels?|wheels?|"
          r"turbines?|engines?|panneaux? solaires?|panneaux?|moteurs?|génératrices?|batteries?|roues?|"
          r"roues? à aubes|réservoirs?|tanks?")
SINK = (r"pumps?|fans?|lights?|lamps?|bulbs?|fridges?|mills?|heaters?|kettles?|phones?|house|homes?|cars?|winch(?:es)?|"
        r"pompes?|lampes?|ampoules?|frigos?|réfrigérateurs?|moulins?|radiateurs?|bouilloires?|téléphones?|"
        r"maisons?|voitures?|treuils?|ventilateurs?|fuses?|fusibles?")
DEVICE = SOURCE + "|" + SINK
OUTSIDE = (r"wall socket|socket|the grid|mains|river|sunlight|full sun|the sun|wind|fuel|petrol|gasoline|diesel|"
           r"prise|secteur|rivière|fleuve|soleil|vent|carburant|essence")
_COUNT = {"single": 1, "one": 1, "seul": 1, "seule": 1, "un": 1, "une": 1, "two": 2, "deux": 2, "three": 3,
          "trois": 3, "four": 4, "quatre": 4, "five": 5, "cinq": 5, "six": 6}
_STOP = {"the", "a", "an", "of", "de", "d", "du", "des", "la", "le", "les", "l", "to", "for", "pour", "with",
         "avec", "and", "et", "in", "en", "is", "est", "that", "qui", "my", "ma", "mon", "its", "single", "seul",
         "seule", "un", "une", "one", "total", "au", "à", "on", "sur"}
_EDGE = re.compile(r"[;:?!]|\.(?=\s|$)|,\s(?=and |et |so |then |puis |but |mais )")
_RATED = re.compile(r"(rated(?: for| at)?|capacity(?: of)?|up to|max(?:imum)?(?: load)?(?: of)?|designed for|"
                    r"conçue? pour|prévue? pour|capacité(?: de)?|jusqu'à|charge maximale(?: de)?|holds? up to)\s*$")
_LIFT = re.compile(r"\b(thrust|lift|poussée|portance)\b")
_EACH = re.compile(r"^\W*(each|apiece|chacune?|par pièce)\b")
_IN = re.compile(r"\b(given|receives?|reçoit|uses?|consumes?|draws?|needs?|takes?|fed|input|consomme|utilise)"
                 r"(?:\s+\w+){0,2}\s*$")
_OUT = re.compile(r"\b(gives?|produces?|generates?|delivers?|outputs?|makes?|produit|fournit|génère|donne)"
                  r"(?:\s+\w+){0,2}\s*$")
_TRAVEL = re.compile(r"\b(send|reach|reaches|fly|flies|travel\w*|deliver\w*|carr(?:y|ies) \w+ (?:from|to)|get \w+ to|"
                     r"arriv\w+|away|get (?:\w+ ){1,2}to|from \w[\w .é-]* to|envoie\w*|envoy\w*|atteint|atteindre|livre\w*|voyage\w*|vole|"
                     r"vers|jusqu'à|de \w[\w .é-]* à)\b", re.I)
_MOTION = re.compile(r"\b(move[sd]?|moving|go(?:es)?|going|driv\w+|rid(?:e|es|ing)|run[s]?|spin[s]?|spinning|rotat\w+|"
                     r"orbit\w*|cross\w*|cruis\w+|launch\w*|accelerat\w+|speed[s]?|race[s]?|rac(?:ing)|sail\w*|"
                     r"fir(?:e|es|ed|ing)|shoot\w*|throw\w*|hurl\w*|tir(?:e|er|é)|jet(?:te|er)|roul\w+|tourn\w+|circul\w+|se déplac\w+|fil(?:e|er)|lanc\w+|accélér\w+|vitesse|navig\w+)\b",
                     re.I)
_HOLD = re.compile(r"\b(hang|hold|holds|holding|lift|lifts|carry|carries|support|supports|bear|bears|hover|raise|"
                   r"hoist|suspend|stays?|keep|soulever|soulève|porter|porte|tenir|tient|retenir|retient|suspendre|"
                   r"hisser|planer|plane|accrocher|supporter|maintenir)\b", re.I)
_LIFTV = re.compile(r"\b(lift|lifts|raise|raises|hoist|hoists|soulever|soulève|hisser|hisse|monter)\b", re.I)
_SIDES = re.compile(r"(\d+(?:[.,]\d+)?)\s?[x×]\s?$")
_TEMP = re.compile(r"(-?\d+(?:[.,]\d+)?)\s?°\s?C\b")
_NUMBER = re.compile(r"\d+(?:[.,  \u202f]\d+)*")


@dataclass
class Role:
    i: int  # the quantity's index in ``Reading.qs``
    q: Quantity
    role: str  # one of the module's roles, or "" when none was read
    owner: str = ""  # what it is said of
    count: int = 1  # how many share it ("two of 150 N each": 2)
    at: int = 0  # where it starts in the request


@dataclass
class Reading:
    text: str
    qs: list
    roles: list = field(default_factory=list)
    unread: list = field(default_factory=list)  # numbers no role was read for, as written
    aside: list = field(default_factory=list)  # the closed list's: {"kind", "text"}, said as not part of the check
    temps: list = field(default_factory=list)  # °C values, in order
    holding: bool = False
    travel: bool = False


def _starts(text: str, qs: list) -> list:
    out, cur = [], 0
    for q in qs:
        i = text.find(q.text, cur)
        if i < 0:
            i = text.find(q.text)
        out.append(max(i, 0))
        if i >= 0 and q.dim != "c":
            cur = i + len(q.text)
    return out


def _clause(text: str, s: int, e: int) -> tuple[str, str]:
    """The words before and after a span, within its clause, lower case."""
    lo = max([m.end() for m in _EDGE.finditer(text, 0, s)] + [max(0, s - 70)])
    m = _EDGE.search(text, e)
    hi = min(m.start() if m else len(text), e + 60)
    return text[lo:s].lower(), text[e:hi].lower()


def _words(s: str) -> list[str]:
    return re.findall(_A + "+", s)


def _owner_after(after: str, nouns: str) -> str:
    m = re.match(r"\W*(?:" + _A + r"+\W+){0,3}?(" + nouns + r")\b", after)
    return m.group(1) if m else ""


def _owner_before(before: str, nouns: str) -> str:
    found = re.findall(r"\b(" + nouns + r")\b", before)
    return found[-1] if found else ""


def _thing(after: str, before: str) -> str:
    """What a load is ("a 1,200 kg car": car; "une palette de 500 kg": palette; "20 kg of rocks": rocks)."""
    m = re.match(r"\W*(?:of |de |d'|d’)?((?:" + _A + r"+\s?){1,2})", after)
    w = [x for x in _words(m.group(1) if m else "") if x not in _STOP]
    if w:
        return w[0]
    b = [x for x in _words(re.sub(r"\b(weighs?|weigh|pèsent|pèse)\s*$", "", before)) if x not in _STOP]
    return b[-1] if b else ""


def _count_before(before: str) -> int:
    m = re.search(r"\b(single|one|two|three|four|five|six|seul|seule|un|une|deux|trois|quatre|cinq|six|\d+)"
                  r"\s+(?:" + _A + r"+\s+){0,2}?(?:" + HOLDER + "|" + MEMBER + r"|legs?|pieds?)\b[^,;]*$", before)
    if not m:
        return 1
    w = m.group(1)
    return int(w) if w.isdigit() else _COUNT.get(w, 1)


def _role(text: str, q: Quantity, s: int, reading: Reading) -> tuple[str, str, int]:
    e = s + len(q.text)
    before, after = _clause(text, s, e)
    d = q.dim
    if d == "mass":
        if _RATED.search(before):
            return "rating", _owner_before(before, HOLDER), 1
        if reading.travel and not reading.holding:
            return "body", _thing(after, before), 1
        return "load", _thing(after, before), AS.load_count(before, after, _A, _COUNT)
    if d == "force":
        if re.match(r"\W*(per|par|/)\s?(cubic met\w+|m3|m³|mètre cube)", after):
            return "lift per volume", "", 1
        if _LIFT.search(after[:25]) or _LIFT.search(before[-30:]):
            return "lift", "", 1
        if _EACH.search(after):
            return "rating", _owner_before(before, HOLDER), _count_before(before)
        if _RATED.search(before) or re.search(r"\b(" + HOLDER + r")\s+(?:de|d'|of|rated)\s*$", before) \
                or _owner_after(after, HOLDER):
            return "rating", _owner_before(before, HOLDER) or _owner_after(after, HOLDER), 1
        if re.search(r"\b(load|charge|weight|poids)\b", before[-20:] + after[:15]):
            return "load", "", 1
        return "", "", 1
    if d == "length":
        if re.match(r"\W*(above|below|over|under|up|off the|au-dessus|en dessous|sous|du sol|from the ground)\b", after):
            if _LIFTV.search(text) or AS.DROPV.search(text):
                return "lift height", "", 1  # lifted or dropped: its height is the energy law's (Cowork, 16:19)
            return "position", "", 1
        if _SIDES.search(before):
            return "section", _owner_after(after, MEMBER) or _owner_before(before, MEMBER), 1
        if re.search(r"diam", before[-15:] + after[:15]):
            return "diameter", _owner_before(before, MEMBER) or _owner_after(after, MEMBER), 1
        if re.match(r"\W*(tall|high|long|de haut|de long|in height|de hauteur)\b", after) or \
                re.search(r"(height|length|hauteur|longueur)\W*(?:of|de)?\s*$", before):
            return ("distance" if reading.travel and not reading.holding else "member length"), \
                _owner_before(before, MEMBER), 1
        own = _owner_after(after, MEMBER) or (
            _owner_before(before, MEMBER) if re.search(r"(de|d'|d’)\s*$", before) else "")
        if own:
            return "diameter", own, 1
        if _LIFTV.search(text) and re.search(r"\b(kg|tonnes?|t)\b", before) and not re.search(r"above|au-dessus", after):
            return "lift height", "", 1
        if reading.travel:
            return "distance", "", 1
        return "", "", 1
    if d == "time":
        return "duration", "", 1
    if d == "power":
        own = (_owner_before(before, DEVICE) if re.search(r"\b(de|d'|d’)\s*$", before) else "") or \
            _owner_after(after, DEVICE) or _owner_before(before, DEVICE)
        way = "out" if _OUT.search(before) else "in" if _IN.search(before) else ""
        return "power" + (f" {way}" if way else ""), own, 1
    if d == "energy":
        if re.match(r"\W*(per|par|/)\s?kg", after):
            return "specific heat", "", 1
        if _IN.search(before):
            return "energy in", _owner_before(before, DEVICE), 1
        own = _owner_after(after, DEVICE) or _owner_before(before, DEVICE)
        if re.search(r"batter", own) or re.search(r"batter\w*[^.;]{0,30}\(\s*$", before):
            return "store", "battery", 1
        return "energy", own, 1
    if d == "voltage":
        if re.search(r"\b(on|at|sur|à|from|du|off)\s+(?:(?:a|an|the|un|une|le|la|l')\s*)?$", before + " ") or \
                re.match(r"\W*(supply|line|mains|outlet|socket|grid|circuit|secteur|réseau|prise|ligne|alimentation)\b",
                         after):
            return "supply voltage", "", 1
        return "battery voltage" if re.search(r"batter", before + after[:20]) else "voltage", "", 1
    if d == "charge":
        return "battery charge", "battery", 1
    if d == "current":
        if re.match(r"\W*(fuse|fusible|breaker|disjoncteur)", after) or re.search(r"(fuse|fusible)\s+(?:de\s+)?$", before):
            return "fuse rating", "fuse", 1
        return "current", "", 1
    if d == "flow":
        return ("flow rating" if _RATED.search(before) or re.search(r"\b(pump|pompe)\b", before) else "flow"), "", 1
    if d == "volume":
        if re.match(r"\W*(?:of \w+ |d'\w+ |de \w+ )?(a|per|par|à la|each|chaque)\s+(minute|hour|second|heure|seconde)",
                    after):
            return "flow", "", 1
        if re.match(r"\W*(of |d'|d’|de )?(helium|hélium|hydrogen|hydrogène|hot air|air chaud)", after):
            return "gas volume", "", 1
        if re.match(r"\W*(of |d'|d’|de )?(water|eau)\b", after):
            return "water amount", "water", 1
        return "volume", "", 1
    if d == "area":
        return "section", _owner_after(after, MEMBER) or _owner_before(before, MEMBER), 1
    if d in ("speed", "c"):  # a speed is a speed only of something said to move (0145, the second read's s097)
        return ("speed", "", 1) if _TRAVEL.search(text) or _MOTION.search(text) else ("", "", 1)
    return "", "", 1


def roles(text: str, qs: list | None = None) -> Reading:
    """Every number of the request with what it is said to be; the numbers given no role are ``unread``."""
    qs = read(text) if qs is None else qs
    r = Reading(text, qs)
    low = text.lower()
    r.travel = any(q.dim in ("speed", "c") for q in qs) or bool(
        _TRAVEL.search(text) and any(q.dim == "length" for q in qs) and any(q.dim == "time" for q in qs))
    r.holding = bool(_HOLD.search(text)) or bool(re.search(r"\b(" + HOLDER + "|" + MEMBER + r")\b", low))
    starts = _starts(text, qs)
    spans = []
    for i, (q, s) in enumerate(zip(qs, starts)):
        role, owner, n = _role(text, q, s, r)
        r.roles.append(Role(i, q, role, owner, n, s))
        spans.append((s, s + len(q.text)))
        if role == "section":
            m = _SIDES.search(text[:s])
            if m:
                spans.append((m.start(1), s))
    AS.mark(text, low, r, spans, _A)
    for m in _TEMP.finditer(text):
        r.temps.append(float(m.group(1).replace(",", ".")))
        spans.append((m.start(), m.end()))
    for m in _NUMBER.finditer(text):
        a, b = m.start(), m.end()
        if any(x <= a < y for x, y in spans):
            continue
        if re.match(r"[-‐]?[A-Za-z]", text[b:b + 2]) or (a and re.match(r"[A-Za-z-]", text[a - 1])):
            continue  # part of a name or grade ("6061-T6", "T6")
        if re.match(r"\s+(?:" + _A + r"+\s+){0,2}?(?:" + HOLDER + "|" + MEMBER + r"|legs?|pieds?)\b", low[b:]):
            continue  # a count ("4 cables")
        if AS.bare_count(text, low, a, b, r):
            continue  # a count of things that carry no load (aside's list)
        r.unread.append(m.group(0).strip())
    r.unread += AS.count_words(low, r, spans, _A, HOLDER + "|" + MEMBER + r"|legs?|pieds?")
    aside_q = {a["text"] for a in r.aside}
    r.unread += [x.q.text for x in r.roles if not x.role and x.q.text not in aside_q]
    return r


def as_read(reading: Reading) -> list[dict]:
    """The values as read, for the reply ("load 1,200 kg, hook rated 10 kN"): role, owner, the request's text."""
    return [{"role": x.role, "owner": x.owner, "text": x.q.text, "count": x.count} for x in reading.roles if x.role]
