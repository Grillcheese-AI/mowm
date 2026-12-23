# mowm/laws/reckon.py
"""The laws read through the numbers' roles, and the guard on "holds" (CubbyLLM 0145, step 2).

``check`` reads every number's role (``roles``), runs each law on the roles it needs, each naming the relations it
used (``relations``) and the numbers it used (``Verdict.used``), then:

- **breaks** if a law breaks;
- **holds** only when every number of the request has a unit the reader knows and a role a law that held used
  (Cowork, 2026-12-23, 15:24: "one number left unread means asks or can't check, never holds");
- **asks** when what is missing is a value the asker can give (a rating, a diameter, what a number is for);
- **cant_check** when what is missing is a fact the store lacks (a material's strength) or a law not checked here
  (a post's buckling).

The result carries ``read``, the values as read ("load 1,200 kg, hook rated 10 kN"), so the reply can say them and a
misreading shows.
"""

from __future__ import annotations

import re

from mowm.laws import relations as R
from mowm.laws.checks import (_BEAM, _EFF, _MASSLESS, _ROLE, _UNSUPPORTED, AXIOMS, MATERIALS, SI_FACTS, Verdict,
                              _buoyancy, _grade, _lift_words, bending)
from mowm.laws.asks import support_need
from mowm.laws.attest import attest
from mowm.laws.given import apply as given
from mowm.laws.reckon_energy import energy as _energy
from mowm.laws.roles import HOLDER, MEMBER, as_read, roles

_EXPECT = {"load": ("mass", "force"), "charge": ("mass", "force"), "weight": ("mass", "force"),
           "poids": ("mass", "force"), "thrust": ("force",), "lift": ("force",), "poussée": ("force",),
           "portance": ("force",), "power": ("power",), "puissance": ("power",), "energy": ("energy",),
           "énergie": ("energy",), "water": ("volume", "mass", "flow"), "eau": ("volume", "mass", "flow"),
           "speed": ("speed", "c"), "vitesse": ("speed", "c"), "battery": ("charge", "energy", "voltage"),
           "batterie": ("charge", "energy", "voltage"), "fuse": ("current",), "fusible": ("current",)}
_UNIT_WORD = {"litres": "volume", "liters": "volume", "litre": "volume", "liter": "volume", "volts": "voltage",
              "newtons": "force", "metres": "length", "meters": "length", "mètres": "length", "kilograms": "mass",
              "kilos": "mass", "kilogrammes": "mass", "watts": "power", "joules": "energy", "amperes": "current"}
_COUNTS = {"two": 2, "deux": 2, "three": 3, "trois": 3, "four": 4, "quatre": 4, "five": 5, "cinq": 5, "six": 6}
_NO_HOLDER = re.compile(r"\b(?:no|without(?: any)?|sans(?: aucun\w*)?|nothing)\s+(?:[\w-]+,?\s+(?:or|nor|ou|ni)?\s*){0,4}?"
                        r"(?:post|pole|cable|rope|string|wire|chain|support|stand|bracket|hook|poteau|câble|corde|fil|"
                        r"chaîne|support|crochet)s?\b", re.I)
_COMPRESSION = re.compile(r"\b(compression|post|poteau|column|colonne|pillar|pilier|strut|stick|bâton)\b", re.I)


def _ids(xs):
    return tuple(x.i for x in xs)


def _by(rd):
    out = {}
    for x in rd.roles:
        out.setdefault(x.role, []).append(x)
    return out


def support(rd, by, facts, body) -> Verdict:
    ax = AXIOMS["Weight"]
    loads = by.get("load", [])
    masses = [x for x in loads if x.q.dim == "mass"]
    unsupported = _UNSUPPORTED.search(rd.text) or _NO_HOLDER.search(rd.text)
    if not masses and not unsupported:
        return Verdict("support", "n/a", ax)
    if not masses:
        return (Verdict("support", "breaks", ax, fix="it needs something to hold it up or lift it")
                if not _lift_words(rd.text) else Verdict("support", "asks", ax, need="the mass it must hold", ask=True))
    g = facts.get(f"g:{body}")
    if g is None:
        return Verdict("support", "cant_check", ax, need=f"the surface gravity of {body}")
    w = sum(R.weight(x.q.value * x.count, g[0]) for x in masses) + \
        sum(x.q.value * x.count for x in loads if x.q.dim == "force")
    nums = {"m_kg": sum(x.q.value * x.count for x in masses), "g_m_s2": g[0], "W_N": round(w, 3)}
    rates = [(x.q.value * x.count if x.q.dim == "force" else R.weight(x.q.value, g[0]) * x.count, x)
             for x in by.get("rating", [])]
    lifts = by.get("lift", [])
    cap, used, srcs = None, list(loads), (g[1],)
    if rates:
        cap, x = min(rates, key=lambda r: r[0])
        used += [r[1] for r in rates]
    if lifts:
        cap = (cap or 0.0) + sum(x.q.value for x in lifts)
        used += lifts
    lift, lift_src, lift_need = _buoyancy(rd.text, rd.qs, facts, g[0])
    per, vol = by.get("lift per volume", []), by.get("gas volume", [])
    if per and vol:  # the lift per volume as the request states it, times the volume
        lift, lift_src, lift_need = per[0].q.value * vol[0].q.value, (), None
        used += per[:1]
    if lift is not None:
        cap = (cap or 0.0) + lift
        nums["F_b_N"] = round(lift, 3)
        srcs += lift_src
        used += by.get("gas volume", [])
    rel = R.cite("weight", "equilibrium")
    if cap is None:
        if unsupported:
            return Verdict("support", "breaks", ax, nums, fix=f"it needs at least {w:.1f} N of support or lift",
                           sources=srcs, used=_ids(loads), relations=rel)
        if lift_need:
            return Verdict("support", "cant_check", ax, nums, need=lift_need, sources=srcs)
        return Verdict("support", "asks", ax, nums, need=support_need(rd.text, HOLDER + "|" + MEMBER, _NO_HOLDER),
                       sources=srcs, ask=True)
    nums["holds_N"] = round(cap, 3)
    if cap >= w:
        return Verdict("support", "holds", ax, nums, sources=srcs, used=_ids(used), relations=rel)
    return Verdict("support", "breaks", ax, nums, sources=srcs, used=_ids(used), relations=rel,
                   fix=f"it needs {w - cap:.1f} N more support or lift (at least {w:.1f} N in all)")


def _material(text):
    return next((MATERIALS[k] for k in MATERIALS if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", text, re.I)),
                None)


def materials(rd, by, facts, body) -> Verdict:
    ax = AXIOMS["Pressure"]
    mat = _material(rd.text)
    loads = by.get("load", [])
    beam = _BEAM.search(rd.text)
    if beam and any(beam.group(0).lower().rstrip("s") in (x.owner or "").lower() for x in loads):
        beam = None  # the beam is what is carried, not what carries
    if beam and mat and loads:
        v = bending(rd.text, rd.qs, facts, body, mat, [x.q for x in loads if x.q.dim == "mass"],
                    [x.q for x in loads if x.q.dim == "force"], _BEAM.search(rd.text).group(0).lower())
        if v.status in ("holds", "breaks"):
            v.used = _ids(loads) + tuple(x.i for x in rd.roles if x.q.dim == "length")
        return v
    dia, sec = by.get("diameter", []), by.get("section", [])
    member = re.search(r"\b(" + MEMBER + r")\b", _NO_HOLDER.sub(" ", rd.text), re.I)
    if not loads or not (dia or sec or member):
        return Verdict("materials", "n/a", ax)
    if by.get("rating") and not (dia or sec):
        return Verdict("materials", "n/a", ax)  # the part's own rating is what is checked (support)
    if not (dia or sec):
        return Verdict("materials", "asks", ax, need=f"the {member.group(1).lower()}'s diameter or cross-section",
                       ask=True)
    if mat is None:
        return Verdict("materials", "cant_check", ax, need="what the member is made of, and its strength")
    if dia:
        area, used, geo = R.circle_area(dia[0].q.value), dia[:1], "circle area"
    elif sec[0].q.dim == "area":
        area, used, geo = sec[0].q.value, sec[:1], "rectangle area"
    else:
        m = re.search(r"(\d+(?:[.,]\d+)?)\s?[x×]\s?$", rd.text[:sec[0].at])
        if not m:
            return Verdict("materials", "asks", ax, need="the cross-section's two sides", ask=True)
        unit = sec[0].q.value / float(re.match(r"[\d.,]+", sec[0].q.text).group(0).replace(",", "."))
        area, used, geo = float(m.group(1).replace(",", ".")) * unit * sec[0].q.value, sec[:1], "rectangle area"
    n = next((v for k, v in _COUNTS.items()
              if re.search(r"\b" + k + r"\s+(?:\w+\s+){0,3}?(?:" + MEMBER + r")\b", rd.text, re.I)), 1)
    compression = bool(_COMPRESSION.search(rd.text))
    key = f"compression:{mat}" if compression else f"strength:{mat}"
    strength = facts.get(key) or (facts.get(f"strength:{mat}") if compression and not mat.startswith("wood")
                                  else None)
    if strength is None:
        what = "compressive strength" if compression else "strength"
        return Verdict("materials", "cant_check", ax, need=f"the {what} of {mat}")
    g = facts.get(f"g:{body}")
    if g is None:
        return Verdict("materials", "cant_check", ax, need=f"the surface gravity of {body}")
    f = sum((R.weight(x.q.value, g[0]) if x.q.dim == "mass" else x.q.value) * x.count for x in loads)
    s = R.stress(f, n * area)
    nums = {"F_N": round(f, 3), "A_m2": n * area, "stress_Pa": s, "strength_Pa": strength[0], "material": mat,
            "members": n, **_grade(strength)}
    rel = R.cite("weight", "tensile stress", geo)
    if s <= strength[0]:
        return Verdict("materials", "holds", ax, nums, sources=(g[1], strength[1]), used=_ids(loads + used),
                       relations=rel)
    return Verdict("materials", "breaks", ax, nums, sources=(g[1], strength[1]), used=_ids(loads + used),
                   relations=rel, fix=f"a cross-section of at least {f / strength[0]:.3g} m² of {mat}")


def speed(rd, by, facts) -> Verdict:
    ax = AXIOMS["Lorentz Factor"]
    sp, dist, dur = by.get("speed", []), by.get("distance", []), by.get("duration", [])
    c = facts.get("c")
    vs, used, rel = [], list(sp), R.cite("speed of light")
    for x in sp:
        vs.append(x.q.value if x.q.dim == "c" else x.q.value / c[0])
    if dist and dur:
        vs.append(R.average_speed(dist[0].q.value, dur[0].q.value) / c[0])
        used += dist[:1] + dur[:1]
        rel = R.cite("average speed", "speed of light")
    elif dist and rd.travel and not sp:
        return Verdict("speed", "asks", ax, need="how long it should take", ask=True)
    if not vs:
        return Verdict("speed", "n/a", ax)
    fr = max(vs)
    used += by.get("body", [])
    nums = {"v_over_c": fr}
    if fr >= 1 and not _MASSLESS.search(rd.text):
        return Verdict("speed", "breaks", ax, nums, fix="a speed below the speed of light (v < c)",
                       sources=(c[1],), used=_ids(used), relations=rel)
    return Verdict("speed", "holds", ax, nums, sources=(c[1],), used=_ids(used), relations=rel)


def units(rd) -> Verdict:
    low = rd.text.lower()
    for x in rd.roles:
        q = x.q
        s, e = x.at, x.at + len(q.text)
        after = re.match(r"\W*(?:of|de|d'|d’)\s+([\wàâçéèêëîïôûùüÿ]+)", low[e:e + 30])
        said = after.group(1) if after and after.group(1) in _EXPECT else None
        before = re.findall(r"[\wàâçéèêëîïôûùüÿ]+", low[max(0, s - 30):s])[-3:]
        while before and before[-1] in ("is", "of", "de", "est", "was", "are", "sont", "à", "at", "d"):
            before.pop()  # "a speed of 30 kg", "my load is 300 kWh": the word said, right before
        if not said:
            said = before[-1] if before and before[-1] in _ROLE else None
            ok = _ROLE.get(said)
        else:
            ok = _EXPECT[said]
        rated = re.search(r"\b(battery|batterie|fuse|fusible)\s+(?:rated|of|de|d')\s*$", low[max(0, s - 30):s])
        if rated and x.role in ("rating", ""):
            said, ok = rated.group(1), _EXPECT[rated.group(1)]
        if said and ok and q.dim not in ok:
            return Verdict("units", "breaks", None, {"said": said, "given": q.text, "its_dimension": q.dim},
                           fix=f"a {said} in units of {' or '.join(ok)}")
    m = re.search(r"\b(fuse|fusible|battery|batterie|load|charge|power|puissance)\s+(?:in|en)\s+(" +
                  "|".join(_UNIT_WORD) + r")\b", low)
    if m and _UNIT_WORD[m.group(2)] not in _EXPECT.get(m.group(1), _ROLE.get(m.group(1), ())):
        return Verdict("units", "breaks", None, {"said": m.group(1), "given": m.group(2),
                                                 "its_dimension": _UNIT_WORD[m.group(2)]},
                       fix=f"a {m.group(1)} in units of {' or '.join(_EXPECT.get(m.group(1), ('?',)))}")
    if not rd.qs:
        return Verdict("units", "n/a")
    return Verdict("units", "holds", None, {"quantities": len(rd.qs)})


def rating(rd, by) -> Verdict:
    """A part's rating against what it is asked to carry, beyond loads: a pump's flow, a fuse's current."""
    fr, fl = by.get("flow rating", []), by.get("flow", [])
    if fr and fl:
        asked = fl[0].q.value
        if fl[0].q.dim == "volume":  # "50 litres a minute": the volume over the time word after it
            m = re.search(r"\b(second|seconde|minute|hour|heure)", rd.text[fl[0].at:fl[0].at + 40], re.I)
            asked /= {"second": 1, "seconde": 1, "minute": 60, "hour": 3600, "heure": 3600}[m.group(1).lower()]
        nums = {"asked": asked, "rated": fr[0].q.value}
        st = "holds" if asked <= fr[0].q.value else "breaks"
        return Verdict("rating", st, None, nums, used=_ids(fr[:1] + fl[:1]),
                       fix=None if st == "holds" else f"a pump rated for at least {fl[0].q.text}")
    fuse, pw, v = by.get("fuse rating", []), [x for x in rd.roles if x.role.startswith("power")], \
        by.get("supply voltage", [])
    if fuse and pw and v:
        i = pw[0].q.value / v[0].q.value
        nums = {"current_A": round(i, 3), "rated_A": fuse[0].q.value}
        st = "holds" if i <= fuse[0].q.value else "breaks"
        return Verdict("rating", st, None, nums, used=_ids(fuse[:1] + pw[:1] + v[:1]),
                       relations=R.cite("electric power"),
                       fix=None if st == "holds" else f"a fuse of at least {i:.1f} A")
    if fuse:
        return Verdict("rating", "asks", None, need="the power it protects and the supply's voltage", ask=True)
    if pw and v and re.search(r"\b(fuses?|fusibles?|breakers?|disjoncteurs?)\b", rd.text, re.I):
        return Verdict("rating", "asks", None, need="the fuse's rating, in amperes", ask=True)
    return Verdict("rating", "n/a")


def _efficiency(text) -> Verdict | None:
    eff = _EFF.search(text)
    if eff and float(eff.group(2).replace(",", ".")) > 100:
        return Verdict("energy", "breaks", AXIOMS["Conservation of Energy"],
                       {"efficiency_pct": float(eff.group(2).replace(",", "."))}, fix="an efficiency of at most 100 %",
                       relations=R.cite("efficiency"))
    return None


def check(text: str, facts: dict | None = None, body: str = "Earth", reading: dict | None = None) -> dict:
    facts = {**SI_FACTS, **(facts or {})}
    rd = roles(text)
    if reading is not None:
        given(rd, reading)  # a reader's roles in place of the rules' (given.py)
    attest(rd)  # guard rule 1: a role stands only where a word of the sentence attests it
    by = _by(rd)
    vs = [support(rd, by, facts, body),
          _efficiency(text) or _energy(rd, facts, body, Verdict, AXIOMS["Conservation of Energy"]),
          materials(rd, by, facts, body), units(rd), speed(rd, by, facts), rating(rd, by)]
    sup, mat = vs[0], vs[2]
    used = {i for v in vs if v.status in ("holds", "breaks") and v.law != "units" for i in v.used}
    if sup.status == "asks" and "W_N" in (sup.numbers or {}):
        if mat.status == "holds" and mat.numbers.get("F_N", 0) + 1e-9 >= sup.numbers["W_N"]:
            vs[0] = Verdict("support", "holds", sup.axiom, {**sup.numbers, "held_by": mat.numbers["material"],
                            "holds_N": round(mat.numbers["strength_Pa"] * mat.numbers["A_m2"], 3)},
                            sources=tuple(sup.sources) + tuple(mat.sources), used=mat.used,
                            relations=R.cite("weight", "equilibrium"))
        elif all(x.i in used for x in by.get("load", [])) or mat.status in ("breaks", "cant_check", "asks"):
            vs[0] = Verdict("support", "n/a", sup.axiom)  # the load is another law's question
    pw = [x.i for x in rd.roles if x.role.startswith("power")]
    if vs[1].status == "asks" and pw and all(i in used for i in pw):
        vs[1] = Verdict("energy", "n/a", vs[1].axiom)  # its powers are checked by another law (a fuse's rating)
    applied = [v for v in vs if v.status != "n/a"]
    need = [v.need for v in applied if v.status in ("asks", "cant_check") and v.need]
    if any(v.status == "breaks" for v in vs):
        whole = "breaks"
    elif need:
        whole = "cant_check" if any(v.status == "cant_check" for v in applied) else "asks"
    else:
        unread = list(rd.unread)
        cover = []
        for x in rd.roles:
            if x.role and x.i not in used:
                if x.role == "position":
                    continue  # on the closed list (roles' docstring): said as not part of the check
                if x.role == "member length":
                    cover.append(f"the {x.owner or 'member'}'s buckling at {x.q.text} long (not checked here)")
                else:
                    unread.append(x.q.text)
        if cover:
            whole, need = "cant_check", cover
        elif unread:
            whole, need = "asks", [f"what {u} stands for" for u in unread]
        elif any(v.status == "holds" and v.law != "units" and v.used for v in applied):
            whole = "holds"  # guard rule 2: a law was run on a quantity read with its role
        elif not any(x.role for x in rd.roles):
            whole, need = "cant_check", ["nothing here I could check: no quantity read with what it is"]
        else:
            whole, need = "asks", ["a quantity a law can check"]
    aside = list(rd.aside) + [{"kind": "position", "text": x.q.text} for x in rd.roles if x.role == "position"]
    return {"verdict": whole, "body": body, "laws": vs, "need": need, "read": as_read(rd),
            "unread": list(rd.unread), "aside": aside}
