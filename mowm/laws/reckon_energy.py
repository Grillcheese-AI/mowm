# mowm/laws/reckon_energy.py
"""The energy law over what feeds what (CubbyLLM 0145, step 2).

A request's devices (a motor, a pump, a battery, a waterwheel) and who feeds whom are read from its verbs: "A drives
/ powers / turns / charges B", "B powered / turned / driven by A", "B runs on A", "from A", "wire A to B", "A for B".
Then, each with the relation it rests on (``relations``):

- **nothing from nothing** (first law, ΔE_int = Q − W): a loop of devices feeding each other, or an output with
  nothing going in ("with no fuel", "by itself", "nothing else"), and no outside source (the grid, a river, the
  sun, fuel): breaks. A cue alone decides nothing: the loop or the "nothing in" must be read beside a device that
  gives out;
- **what feeds gives at least what it feeds** (W = P Δt; efficiency at most 1): along each edge with both powers
  stated, the fed one's need at most the feeder's;
- **lifting** (U = m g h): the energy given at least m g h;
- **heating** (Q = m c ΔT): a heater's P Δt at least m c ΔT;
- **storing** (P = I V, so E = V · charge): a battery's energy at least its load's P Δt; a charger's P Δt at
  least the battery's energy.

Each verdict names the quantities it used (``used``), for the guard on "holds".
"""

from __future__ import annotations

import re

from mowm.laws import relations as R
from mowm.laws.asks import device
from mowm.laws.roles import DEVICE, OUTSIDE, Reading

_DRIVE = re.compile(r"\b(drives?|powers?|runs?(?! on)|turns?|charges?|feeds?|fills?|heats?|warms?|"
                    r"actionne|alimente|fait tourner|entraîne|recharge|remplit|chauffe)\b", re.I)
_PASSIVE = re.compile(r"\b(driven|powered|run(?= +(?:by|off)\b)|turned|charged|fed|filled|runs on|running on|on the \w+ (?:of|from)|"
                      r"alimentée?s?|actionnée?s?|entraînée?s?|tournée?s?|chargée?s?|remplie?s?|fonctionne sur|"
                      r"tourne sur)\s*(?:by|par|)?\b", re.I)
_FROM = re.compile(r"\b(from|à partir d[eu]|à partir de l[ae]|à partir de)\s+", re.I)
_WIRE = re.compile(r"\b(wire|connect|plug|branche[rz]?|relie[rz]?)\b", re.I)
_FOR = re.compile(r"\b(for|pour)\b", re.I)
_NONE_IN = re.compile(
    r"\b(?:with\s+|and\s+)?(?:no|without(?: any)?|sans(?: aucun\w*)?(?: autre)?)\s+(?:power|energy|fuel|battery|"
    r"sun|wind|input|carburant|énergie|alimentation|batterie|soleil|vent)\b(?:[,\s]+(?:or|and|ou|et|nor)?\s*"
    r"(?:fuel|battery|sun|wind|power|carburant|batterie|soleil|vent))*(?:\s+going in)?|"
    r"\bnothing else\b|\bwith nothing\b|\bsans rien\b|\brien d'autre\b|\bempty battery\b|\bbatterie vide\b|"
    r"\bby itself\b|\bon its own\b|\bitself\b|\btout seul\b|\bpar (?:lui|elle)-même\b", re.I)
_SELF = re.compile(r"\b(its own|their own|own charge|ce même|cette même|the same|same)\b|\bit fills\b", re.I)
_PERPETUAL = re.compile(r"\b(perpetual motion|perpetuum mobile|mouvement perpétuel|over-?unity)\b", re.I)


_LIFTER = r"motors?|moteurs?|winch(?:es)?|treuils?|cranes?|grues?|lifts?|elevators?|ascenseurs?|hoists?|palans?|engines?"
_HEATER = (r"water heaters?|chauffe-eau|heaters?|kettles?|bouilloires?|boilers?|chaudières?|radiators?|radiateurs?|"
           r"stoves?|réchauds?|immersion heaters?|thermoplongeurs?")


def _lemma(w: str) -> str:
    w = w.lower().replace("solar ", "").replace(" solaires", "").replace(" solaire", "")
    w = re.sub(r"(es|s|x)$", "", w) if len(w) > 4 else w
    return {"water wheel": "waterwheel", "roue à aube": "roue"}.get(w, w)


def devices(text: str) -> list[tuple[int, str]]:
    return [(m.start(), _lemma(m.group(0))) for m in re.finditer(r"\b(" + DEVICE + r")\b", text, re.I)]


def _outside(text: str) -> bool:
    blank = _NONE_IN.sub(" ", text)
    return bool(re.search(r"\b(" + OUTSIDE + r")\b", blank, re.I))


def _clause_of(text: str, at: int) -> tuple[int, int]:
    lo = max([m.end() for m in re.finditer(r"[;:.!?](?:\s|$)", text[:at])] + [0])
    m = re.search(r"[;:.!?](?:\s|$)", text[at:])
    return lo, at + m.start() if m else len(text)


def edges(text: str) -> set[tuple[str, str]]:
    """(feeder, fed), by device lemma; "outside" for a source from outside."""
    devs, out = devices(text), set()

    def near(lo, hi, last):
        c = [d for d in devs if lo <= d[0] < hi]
        return (c[-1][1] if last else c[0][1]) if c else None

    for rx, passive in ((_PASSIVE, True), (_DRIVE, False)):
        for m in rx.finditer(text):
            lo, hi = _clause_of(text, m.start())
            before, after = near(lo, m.start(), True), near(m.end(), hi, False)
            if passive and re.search(r"\b(" + OUTSIDE + r")\b", text[m.end():m.end() + 25], re.I):
                after = "outside"
            if before and after:
                out.add((after, before) if passive else (before, after))
    for m in _FROM.finditer(text):
        nxt = re.match(r"(?:\W*\w+){0,4}?\W*\b(" + DEVICE + r")\b", text[m.end():], re.I)
        lo, _ = _clause_of(text, m.start())
        fed = near(lo, m.start(), True)
        if nxt and fed:
            out.add((_lemma(nxt.group(1)), fed))
        elif fed and re.match(r"\W*(?:the\s+|a\s+|la\s+|le\s+|l')?(" + OUTSIDE + r")\b", text[m.end():], re.I):
            out.add(("outside", fed))
    for m in _WIRE.finditer(text):
        lo, hi = _clause_of(text, m.start())
        a = near(m.end(), hi, False)
        t = re.search(r"\b(to|into|sur|à)\b", text[m.end():hi], re.I)
        b = near(m.end() + t.end(), hi, False) if t else None
        if a and b and a != b:
            out.add((a, b))
    for m in _FOR.finditer(text):
        lo, hi = _clause_of(text, m.start())
        a, b = near(lo, m.start(), True), near(m.end(), hi, False)
        if a and b and a != b and re.match(r"batter|panel|panneau|generat|génératr|dynamo", a):
            out.add((a, b))
    return out


def _cycle(es: set) -> bool:
    g = {}
    for a, b in es:
        if a == b:
            return True
        g.setdefault(a, set()).add(b)

    def reach(a, b, seen):
        return any(n == b or (n not in seen and reach(n, b, seen | {n})) for n in g.get(a, ()))
    return any(reach(b, a, {b}) for a, b in es)


def energy(rd: Reading, facts: dict, body: str, Verdict, ax) -> object:
    text, roles = rd.text, rd.roles
    es, outside = edges(text), _outside(text)
    by = {}
    for x in roles:
        by.setdefault(x.role.split(" ")[0] if x.role.startswith("power") else x.role, []).append(x)
    ids = lambda xs: tuple(x.i for x in xs)  # noqa: E731
    outside = outside or "supply voltage" in by  # a device on a stated supply is fed from outside
    loop = _cycle({e for e in es if "outside" not in e})
    none_in = bool(_NONE_IN.search(text)) or bool(_SELF.search(text) and es)
    gives = bool(es) or bool(_DRIVE.search(text))
    if (_PERPETUAL.search(text) and devices(text)) or ((loop or (none_in and gives)) and not outside):
        why = "a loop of devices feeding each other" if loop else "an output with nothing going in"
        return Verdict("energy", "breaks", ax, {"claim": why}, fix="the output can be at most what goes in; "
                       "it needs a source from outside (the grid, fuel, the sun, a river)",
                       used=ids(by.get("power", []) + by.get("energy", [])),
                       relations=R.cite("first law"))
    g = facts.get(f"g:{body}")
    load, lift_h, e_in = by.get("load", []), by.get("lift height", []), by.get("energy in", [])
    if load and lift_h and e_in:
        if g is None:
            return Verdict("energy", "cant_check", ax, need=f"the surface gravity of {body}")
        need = R.potential(sum(x.q.value * x.count for x in load), g[0], lift_h[0].q.value)
        got = sum(x.q.value for x in e_in)
        nums = {"needed_J": round(need, 1), "given_J": got, "dim": "energy"}
        used = ids(load + lift_h + e_in)
        if need > got:
            return Verdict("energy", "breaks", ax, nums, fix=f"at least {need:.0f} J to lift it", sources=(g[1],),
                           used=used, relations=R.cite("potential energy"))
        return Verdict("energy", "holds", ax, nums, sources=(g[1],), used=used, relations=R.cite("potential energy"))
    pw, dur = by.get("power", []), by.get("duration", [])
    if load and lift_h and (pw or dur):  # lifting by a motor: what it gives in the time, at least m g h
        if g is None:
            return Verdict("energy", "cant_check", ax, need=f"the surface gravity of {body}")
        who = device(text, _LIFTER, "motor")
        if not pw:
            return Verdict("energy", "asks", ax, need=f"the {who}'s power", ask=True)
        if not dur:
            return Verdict("energy", "asks", ax, need="how long the lift should take", ask=True)
        need = R.potential(sum(x.q.value * x.count for x in load), g[0], lift_h[0].q.value)
        got = R.work_of(pw[0].q.value, dur[0].q.value)
        nums = {"needed_J": round(need, 1), "given_J": round(got, 1), "dim": "energy"}
        used, rel = ids(load + lift_h + pw[:1] + dur[:1]), R.cite("potential energy", "power")
        if need > got:
            return Verdict("energy", "breaks", ax, nums, fix=f"at least {need / dur[0].q.value:.0f} W for that time",
                           sources=(g[1],), used=used, relations=rel)
        return Verdict("energy", "holds", ax, nums, sources=(g[1],), used=used, relations=rel)
    water = by.get("water amount", [])
    wet = water or any(x.owner in ("water", "eau") for x in load)
    c_given = by.get("specific heat", [])
    if len(rd.temps) >= 2 and (c_given or wet):
        who = device(text, _HEATER, "heater")
        if not (pw and dur):
            what = (f"the {who}'s power" if not pw else "") + (" and " if not pw and not dur else "") + \
                (f"how long the {who} runs" if not dur else "")
            return Verdict("energy", "asks", ax, need=what, ask=True)
        m = sum(x.q.value for x in load if x.owner in ("water", "eau"))
        srcs = ()
        if water:
            rho = facts.get("density:water")
            if rho is None:
                return Verdict("energy", "cant_check", ax, need="the density of water")
            m, srcs = water[0].q.value * rho[0], (rho[1],)
        if not m:
            return Verdict("energy", "asks", ax, need="the mass of what is heated", ask=True)
        c = (c_given[0].q.value, None) if c_given else tuple(facts.get("specific heat:water") or (None, None))
        if c[0] is None:
            return Verdict("energy", "cant_check", ax, need="the specific heat of water")
        srcs += (c[1],) if c[1] else ()
        need = R.heat(m, c[0], abs(rd.temps[1] - rd.temps[0]))
        got = R.work_of(pw[0].q.value, dur[0].q.value)
        nums = {"needed_J": round(need), "given_J": round(got), "dim": "energy"}
        used = ids(water + c_given + pw[:1] + dur[:1]) + tuple(x.i for x in load if x.owner in ("water", "eau"))
        rel = R.cite("heat", "power")
        if need > got:
            return Verdict("energy", "breaks", ax, nums, fix=f"at least {need / dur[0].q.value:.0f} W for that time",
                           sources=srcs, used=used, relations=rel)
        return Verdict("energy", "holds", ax, nums, sources=srcs, used=used, relations=rel)
    store = by.get("store", [])
    volt, charge = by.get("battery voltage", []), by.get("battery charge", [])
    cap, cap_used, rel = None, (), ()
    if volt and charge:
        cap, cap_used, rel = volt[0].q.value * charge[0].q.value, ids(volt[:1] + charge[:1] + store[:1]), \
            R.cite("electric power", "power")
        if store and abs(store[0].q.value - cap) > 0.05 * cap:
            return Verdict("units", "breaks", None, {"said": store[0].q.text, "given": f"{cap / 3.6e6:g} kWh"},
                           fix="the battery's energy as its voltage times its charge", used=cap_used)
    elif store:
        cap, cap_used = store[0].q.value, ids(store[:1])
    if cap is not None and dur:
        src = [x for x in pw if re.search(r"panel|panneau|generat|génératr|dynamo|charger|chargeur", x.owner)]
        sink = [x for x in pw if x not in src]
        if src:  # a charger: what it gives in the time, at least the battery's energy
            got = R.work_of(src[0].q.value, dur[0].q.value)
            nums, used = {"needed_J": cap, "given_J": got, "dim": "energy"}, cap_used + ids(src[:1] + dur[:1])
            ok = got >= cap
        elif sink:
            need = R.work_of(sum(x.q.value for x in sink), dur[0].q.value)
            nums, used = {"needed_J": need, "given_J": cap, "dim": "energy"}, cap_used + ids(sink + dur[:1])
            ok = need <= cap
        else:
            return Verdict("energy", "asks", ax, need="what the battery runs, and its power", ask=True)
        rel = rel + R.cite("power")
        if not ok:
            return Verdict("energy", "breaks", ax, nums, fix="more energy stored, or less time", used=used, relations=rel)
        return Verdict("energy", "holds", ax, nums, used=used, relations=rel)
    if cap is None and dur and pw and re.search(r"\b(batter(?:y|ies)|batteries|piles?|accumulateurs?|power ?banks?)\b",
                                                text, re.I):
        return Verdict("energy", "asks", ax, need="the battery's stored energy (in Wh, or its voltage and Ah)", ask=True)
    ins = [x for x in roles if x.role == "power in"]
    outs = [x for x in roles if x.role == "power out"]
    if ins and outs:  # one device's own in and out: what comes out at most what goes in
        i, o = sum(x.q.value for x in ins), sum(x.q.value for x in outs)
        nums, used = {"in": i, "out": o, "dim": "power"}, ids(ins + outs)
        if o > i:
            return Verdict("energy", "breaks", ax, nums, fix=f"the output can be at most {i:g} (what goes in)",
                           used=used, relations=R.cite("power", "efficiency"))
        return Verdict("energy", "holds", ax, nums, used=used, relations=R.cite("power", "efficiency"))
    if pw:
        p = {}
        for x in pw:
            p.setdefault(_lemma(x.owner), x) if x.owner else None
        checked, used = [], []
        for a, b in sorted(es):
            if a in p and b in p:
                checked.append((a, b))
                used += [p[a], p[b]]
                if p[b].q.value > p[a].q.value:
                    return Verdict("energy", "breaks", ax, {"in": p[a].q.value, "out": p[b].q.value, "dim": "power"},
                                   fix=f"a {b} of at most {p[a].q.text}, or a {a} of at least {p[b].q.text}",
                                   used=ids(used), relations=R.cite("power", "efficiency"))
            elif b in p and (a == "outside" or (outside and a not in p)):
                checked.append((a, b))
                used.append(p[b])
        if checked:
            return Verdict("energy", "holds", ax, {"edges": checked}, used=ids(used),
                           relations=R.cite("power", "efficiency"))
        if outside and len(pw) == 1:
            return Verdict("energy", "holds", ax, {"from": "outside"}, used=ids(pw), relations=R.cite("first law"))
        return Verdict("energy", "asks", ax, need="what feeds what, and each one's power", ask=True)
    return Verdict("energy", "n/a", ax)
