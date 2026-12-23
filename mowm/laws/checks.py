# mowm/laws/checks.py
"""The reality world's first five laws, as checks a make request's numbers must pass.

CubbyLLM order 0145.

Nick, 2026-12-22: "I can draw something that is not part of physics law, but I cannot build
something that does not respect a specific law on earth (gravity)". Each check evaluates one of
MoWM's physics axioms, read from the physics domain's own table at import (``AXIOMS``: name, domain,
formula), never retyped; every value it needs is a quantity the request states or a fact the caller
hands in with its source (``Facts``). A missing one gives ``cant_check`` and names what is needed:
no default ever stands in (MoWM's formula executor reads a missing variable as 0.0, so these checks
do not go through it for that).

- **support** (Weight, ``W = m * g``; Buoyancy, ``F_b = rho_f * V * g``): anything with mass is held
  or lifted;
- **energy** (Conservation of Energy): no device gives out more than goes in; no perpetual motion;
- **materials** (Pressure, ``P = F / A``, read as the stress on the part that bears the load):
  within the material's strength, a fact with its source; bending is not checked (MoWM holds no
  bending law yet);
- **units**: a quantity's dimensions agree with what the request says it is;
- **speed** (Lorentz Factor, ``gamma = 1 / sqrt(1 - v^2/c^2)``, defined only for v < c): nothing
  with mass at or beyond the speed of light.

A verdict is ``breaks`` (the law, the numbers, and what would make it hold when that can be
computed), ``holds``, ``cant_check`` (what is needed) or ``n/a`` (the check does not apply).
``check`` gives the request's whole verdict: ``breaks`` if any check breaks; else ``cant_check`` if
any that applies cannot be read; else ``holds`` ("holds under these checks", a scope, never "safe"),
when at least one applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from mowm.domains import physics as _physics
from mowm.laws.quantities import Quantity, of_dim, read

_BY_NAME = {name: (domain, formula) for name, domain, formula, _ in _physics._ALL_PHYSICS}
USED = (
    "Weight",
    "Buoyancy",
    "Pressure",
    "Conservation of Energy",
    "Lorentz Factor",
    "Bending Stress",
    "Section Modulus (rectangle)",
    "Section Modulus (circle)",
    "Cantilever Moment (end load; from Torque)",
    "Simply Supported Moment (centre load; from Torque and equilibrium)",
)
AXIOMS = {n: {"name": n, "domain": _BY_NAME[n][0], "formula": _BY_NAME[n][1]} for n in USED}

# The SI's defined constants (exact by definition; not measured values): standard gravity
# (3rd CGPM, 1901) and the speed of light (17th CGPM, 1983). Every other value (another body's
# gravity, a material's strength, a gas's density) is the caller's, from the store.
SI_FACTS = {
    "g:Earth": (9.80665, "SI standard acceleration of gravity, 3rd CGPM (1901)"),
    "c": (299_792_458.0, "SI definition of the metre, 17th CGPM (1983)"),
}

MATERIALS = {
    "steel": "steel",
    "acier": "steel",
    "aluminium": "aluminium",
    "aluminum": "aluminium",
    "wood": "wood",
    "bois": "wood",
    "concrete": "concrete",
    "béton": "concrete",
    "glass": "glass",
    "verre": "glass",
    "rope": "rope",
    "corde": "rope",
    "copper": "copper",
    "cuivre": "copper",
    "iron": "iron",
    "fer": "iron",
    "titanium": "titanium",
    "titane": "titanium",
    "paper": "paper",
    "papier": "paper",
    "cardboard": "cardboard",
    "carton": "cardboard",
    "ice": "ice",
    "glace": "ice",
    "brick": "brick",
    "brique": "brick",
    "plastic": "plastic",
    "plastique": "plastic",
}
GASES = {
    "helium": "helium",
    "hélium": "helium",
    "hydrogen": "hydrogen",
    "hydrogène": "hydrogen",
    "hot air": "hot air",
    "air chaud": "hot air",
}
_RATED = re.compile(
    r"(rated|holds?|holding|capacity|supports?|bears?|lift|thrust|carries|up to|maximum|max|"
    r"supporte|porte|portance|poussée|jusqu'à|capacité|charge maximale)\W*(?:\w+\W+){0,3}$"
)
_UNSUPPORTED = re.compile(
    r"\b(float(?:s|ing)? in (?:the )?(?:air|mid-?air)|hover(?:s|ing)?|levitat\w+|"
    r"nothing (?:holding|under|supporting)|without (?:any )?support|no support|in mid-?air|"
    r"flotte\w* dans les airs|en lévitation|lévite\w*|sans (?:aucun )?support|"
    r"rien (?:ne )?(?:le |la )?(?:tient|soutient))",
    re.I,
)
_PERPETUAL = re.compile(
    r"\b(perpetual motion|perpetuum mobile|free energy|over-?unity|runs? forever|"
    r"(?:more|greater) energy (?:out )?than|without (?:any )?(?:power|fuel|energy)(?: input)?|"
    r"mouvement perpétuel|énergie gratuite|plus d'énergie que|sans (?:aucune )?(?:énergie|"
    r"carburant|alimentation)|pour toujours)",
    re.I,
)
_IN = re.compile(
    r"(uses?|consumes?|draws?|takes?|input|fed|from|needs?|consomme|utilise|entrée|reçoit)"
    r"\W*(?:\w+\W+){0,3}$"
)
_OUT = re.compile(
    r"(gives?|produces?|outputs?|generates?|delivers?|returns?|"
    r"produit|fournit|sortie|donne|génère)"
    r"\W*(?:\w+\W+){0,3}$"
)
_EFF = re.compile(r"(efficiency|efficacité|rendement)\D{0,20}?(\d+(?:[.,]\d+)?)\s?%", re.I)
_MASSLESS = re.compile(
    r"\b(light beam|beam of light|photons?|laser|radio waves?|radio signal|rayon de lumière|rayon lumineux|faisceau"
    r"|onde radio|ondes radio|signal radio)\b", re.I   # not bare "lumière": "la vitesse de la lumière" has mass (0145)
)
_ROLE = {
    "load": ("mass", "force"),
    "weight": ("mass", "force"),
    "weighs": ("mass", "force"),
    "mass": ("mass",),
    "poids": ("mass", "force"),
    "pèse": ("mass", "force"),
    "masse": ("mass",),
    "speed": ("speed", "c"),
    "vitesse": ("speed", "c"),
    "length": ("length",),
    "long": ("length",),
    "height": ("length",),
    "tall": ("length",),
    "span": ("length",),
    "longueur": ("length",),
    "hauteur": ("length",),
    "portée": ("length",),
    "power": ("power",),
    "puissance": ("power",),
    "energy": ("energy",),
    "énergie": ("energy",),
    "area": ("area",),
    "surface": ("area",),
    "section": ("area",),
    "volume": ("volume",),
    "pressure": ("pressure",),
    "stress": ("pressure",),
    "strength": ("pressure",),
    "pression": ("pressure",),
    "force": ("force",),
    "duration": ("time",),
    "durée": ("time",),
}


@dataclass
class Verdict:
    law: str  # support | energy | materials | units | speed
    status: str  # breaks | holds | cant_check | n/a
    axiom: dict | None = None  # the MoWM axiom it evaluated
    numbers: dict = field(default_factory=dict)
    need: str | None = None  # for cant_check: what is needed
    fix: str | None = None  # for breaks: what would make it hold, when computable
    sources: tuple = ()  # the facts it read, with their sources
    used: tuple = ()  # the request's quantities it used, by index (0145 step 2: the guard on "holds")
    relations: tuple = ()  # the relations it computed with, cited (``relations.cite``)
    ask: bool = False  # for asks: the need is a value the asker can give


def _fact(facts, key):
    return facts.get(key) if facts else None


def _grade(strength) -> dict:
    """A material fact's optional third element: the grade a plain word was taken as and the strength's basis
    ({"grade": "AISI 301, annealed", "basis": "tensile yield (Fty)"}), passed into the verdict's numbers."""
    extra = strength[2] if len(strength) > 2 and isinstance(strength[2], dict) else {}
    return {k: extra[k] for k in ("grade", "basis") if k in extra}


def support(text: str, qs: list[Quantity], facts: dict, body: str) -> Verdict:
    ax = AXIOMS["Weight"]
    masses = of_dim(qs, "mass")
    unsupported = _UNSUPPORTED.search(text)
    if not masses and not unsupported:
        return Verdict("support", "n/a", ax)
    if not masses:
        return (
            Verdict(
                "support",
                "breaks",
                ax,
                {},
                fix="it needs something to hold it up or lift it",
                need=None,
            )
            if not _lift_words(text)
            else Verdict("support", "cant_check", ax, need="the mass it must hold")
        )
    load, rated = masses[0], [q for q in masses[1:] if _RATED.search(q.before)]
    g = _fact(facts, f"g:{body}")
    if g is None:
        return Verdict("support", "cant_check", ax, need=f"the surface gravity of {body}")
    w = load.value * g[0]
    nums = {"m_kg": load.value, "g_m_s2": g[0], "W_N": round(w, 3)}
    caps = [q.value for q in of_dim(qs, "force") if _RATED.search(q.before)] + [
        q.value * g[0] for q in rated
    ]
    lift, lift_src, lift_need = _buoyancy(text, qs, facts, g[0])
    if lift is not None:
        caps.append(lift)
        nums["F_b_N"] = round(lift, 3)
    if not caps:
        if unsupported:
            return Verdict(
                "support",
                "breaks",
                ax,
                nums,
                fix=f"it needs at least {w:.1f} N of support or lift",
                sources=(g[1],),
            )
        return Verdict(
            "support",
            "cant_check",
            ax,
            nums,
            need=lift_need or "what holds it up: a support's rating or the lift",
            sources=(g[1],),
        )
    cap = max(caps)
    nums["holds_N"] = round(cap, 3)
    srcs = (g[1],) + lift_src
    if cap >= w:
        return Verdict("support", "holds", ax, nums, sources=srcs)
    return Verdict(
        "support",
        "breaks",
        ax,
        nums,
        fix=f"it needs {w - cap:.1f} N more support or lift (at least {w:.1f} N in all)",
        sources=srcs,
    )


def _lift_words(text: str) -> bool:
    return bool(
        re.search(
            r"\b(balloon|ballon|wing|aile|rotor|propeller|hélice|rocket|fusée|engine|moteur)\b",
            text,
            re.I,
        )
    )


def _buoyancy(text, qs, facts, g):
    """F_b = (rho_air - rho_gas) * V * g for a named lifting gas, the densities from the facts."""
    gas = next(
        (GASES[k] for k in GASES if re.search(r"\b" + re.escape(k) + r"\b", text, re.I)), None
    )
    vols = of_dim(qs, "volume")
    if gas is None or not vols:
        return None, (), None
    air, rho = _fact(facts, "density:air"), _fact(facts, f"density:{gas}")
    if air is None or rho is None:
        return None, (), f"the densities of air and {gas}"
    return (air[0] - rho[0]) * vols[0].value * g, (air[1], rho[1]), None


def energy(text: str, qs: list[Quantity], facts: dict) -> Verdict:
    ax = AXIOMS["Conservation of Energy"]
    if _PERPETUAL.search(text):
        return Verdict(
            "energy",
            "breaks",
            ax,
            {"claim": _PERPETUAL.search(text).group(0)},
            fix="the output can be at most what goes in; it needs a power source",
        )
    eff = _EFF.search(text)
    if eff and float(eff.group(2).replace(",", ".")) > 100:
        return Verdict(
            "energy",
            "breaks",
            ax,
            {"efficiency_pct": float(eff.group(2).replace(",", "."))},
            fix="an efficiency of at most 100 %",
        )
    flows = of_dim(qs, "power") + of_dim(qs, "energy")
    if not flows:
        return Verdict("energy", "n/a", ax)
    ins = [q for q in flows if _IN.search(q.before)]
    outs = [q for q in flows if _OUT.search(q.before)]
    if not ins or not outs:
        return Verdict("energy", "cant_check", ax, need="both what goes in and what comes out")
    if {q.dim for q in ins} != {q.dim for q in outs}:
        return Verdict(
            "energy", "cant_check", ax, need="what goes in and what comes out in the same terms"
        )
    i, o = sum(q.value for q in ins), sum(q.value for q in outs)
    nums = {"in": i, "out": o, "dim": ins[0].dim}
    if o > i:
        return Verdict(
            "energy", "breaks", ax, nums, fix=f"the output can be at most {i:g} (what goes in)"
        )
    return Verdict("energy", "holds", ax, nums)


def materials(text: str, qs: list[Quantity], facts: dict, body: str) -> Verdict:
    ax = AXIOMS["Pressure"]
    mat = next(
        (
            MATERIALS[k]
            for k in MATERIALS
            if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", text, re.I)
        ),
        None,
    )
    masses, forces = (
        of_dim(qs, "mass"),
        [q for q in of_dim(qs, "force") if not _RATED.search(q.before)],
    )
    if mat is None or not (masses or forces):
        return Verdict("materials", "n/a", ax)
    beam = _BEAM.search(text)
    if beam:
        return bending(text, qs, facts, body, mat, masses, forces, beam.group(0).lower())
    areas = of_dim(qs, "area")
    if not areas:
        return Verdict("materials", "cant_check", ax, need="the cross-section that bears the load")
    strength = _fact(facts, f"strength:{mat}")
    if strength is None:
        return Verdict("materials", "cant_check", ax, need=f"the strength of {mat}")
    g = _fact(facts, f"g:{body}")
    if forces:
        f, srcs = forces[0].value, (strength[1],)
    elif g is None:
        return Verdict("materials", "cant_check", ax, need=f"the surface gravity of {body}")
    else:
        f, srcs = masses[0].value * g[0], (g[1], strength[1])
    stress = f / areas[0].value
    nums = {
        "F_N": round(f, 3),
        "A_m2": areas[0].value,
        "stress_Pa": stress,
        "strength_Pa": strength[0],
        "material": mat,
        **_grade(strength),
    }
    if stress <= strength[0]:
        return Verdict("materials", "holds", ax, nums, sources=srcs)
    return Verdict(
        "materials",
        "breaks",
        ax,
        nums,
        sources=srcs,
        fix=f"a cross-section of at least {f / strength[0]:.3g} m² of {mat}",
    )


_BEAM = re.compile(
    r"\b(cantilever|porte-à-faux|en porte à faux|beam|poutre|plank|planche|shelf|étagère|"
    r"bridge|pont|span|portée)\b",
    re.I,
)
_CANTILEVER = re.compile(
    r"\b(cantilever|porte-à-faux|en porte à faux|overhang|en surplomb)\b", re.I
)
_WIDE = re.compile(r"(wide|width|broad|large|largeur|de large)\W*$")
_DEEP = re.compile(r"(deep|depth|thick|thickness|high|tall|épais|épaisseur|de haut|hauteur)\W*$")
_DIAM = re.compile(r"(diameter|diamètre|round|rod|tige|tube|pipe)\W*(?:\w+\W+){0,2}$")
_LONG = re.compile(r"(long|length|span|longueur|portée|de long)\W*$")


def _after(text: str, q: Quantity) -> str:
    i = text.find(q.text)
    return text[i + len(q.text) : i + len(q.text) + 25].lower() if i >= 0 else ""


def bending(text, qs, facts, body, mat, masses, forces, kind) -> Verdict:
    """f_b = M / Z against the material's strength, for an end-loaded cantilever or a centre-loaded
    simply supported beam (the only two moments MoWM holds); anything else is cant_check."""
    ax = AXIOMS["Bending Stress"]
    lengths = of_dim(qs, "length")
    role = {}
    for q in lengths:
        after, before = _after(text, q), q.before
        for name, rx in (("b", _WIDE), ("h", _DEEP), ("d", _DIAM), ("L", _LONG)):
            if rx.search(before) or re.match(
                r"\s*(?:" + rx.pattern.rstrip("$").rstrip("\\W*") + ")", after
            ):
                role.setdefault(name, q.value)
                break
    if "L" not in role and lengths:
        role["L"] = max(q.value for q in lengths)  # the span: the longest length
    if "L" not in role:
        return Verdict("materials", "cant_check", ax, need="the beam's length")
    if "d" in role:
        z, zax = 3.141592653589793 * role["d"] ** 3 / 32, AXIOMS["Section Modulus (circle)"]
    elif "b" in role and "h" in role:
        z, zax = role["b"] * role["h"] ** 2 / 6, AXIOMS["Section Modulus (rectangle)"]
    else:
        return Verdict(
            "materials", "cant_check", ax, need="the beam's width and depth, or its diameter"
        )
    g = _fact(facts, f"g:{body}")
    if forces:
        p, srcs = forces[0].value, ()
    elif g is None:
        return Verdict("materials", "cant_check", ax, need=f"the surface gravity of {body}")
    else:
        p, srcs = masses[0].value * g[0], (g[1],)
    if _CANTILEVER.search(text):
        m, max_ = p * role["L"], AXIOMS["Cantilever Moment (end load; from Torque)"]
    elif re.search(r"\b(centre|center|middle|milieu|mid-?span)\b", text, re.I):
        m = p * role["L"] / 4
        max_ = AXIOMS["Simply Supported Moment (centre load; from Torque and equilibrium)"]
    else:
        return Verdict(
            "materials",
            "cant_check",
            ax,
            need="where the load sits (at a cantilever's end or a beam's centre)",
        )
    strength = _fact(facts, f"bending:{mat}") or _fact(facts, f"strength:{mat}")
    if strength is None:
        return Verdict("materials", "cant_check", ax, need=f"the strength of {mat}")
    f_b = m / z
    nums = {
        "P_N": round(p, 3),
        "L_m": role["L"],
        "Z_m3": z,
        "M_Nm": round(m, 3),
        "stress_Pa": f_b,
        "strength_Pa": strength[0],
        "material": mat,
        "moment": max_["name"],
        "section": zax["name"],
        **_grade(strength),
    }
    srcs = srcs + (strength[1],)
    if f_b <= strength[0]:
        return Verdict("materials", "holds", ax, nums, sources=srcs)
    return Verdict(
        "materials",
        "breaks",
        ax,
        nums,
        sources=srcs,
        fix=f"a section modulus of at least {m / strength[0]:.3g} m³ (a deeper or wider "
        f"section), or a shorter span",
    )


def units(text: str, qs: list[Quantity]) -> Verdict:
    if not qs:
        return Verdict("units", "n/a")
    for q in qs:
        words = re.findall(r"[\wàâçéèêëîïôûùüÿ]+", q.before)[-3:]
        role = next((w for w in reversed(words) if w in _ROLE), None)
        if role and q.dim not in _ROLE[role]:
            return Verdict(
                "units",
                "breaks",
                None,
                {"said": role, "given": q.text, "its_dimension": q.dim},
                fix=f"a {role} in units of {' or '.join(_ROLE[role])}",
            )
    return Verdict("units", "holds", None, {"quantities": len(qs)})


def speed(text: str, qs: list[Quantity], facts: dict) -> Verdict:
    ax = AXIOMS["Lorentz Factor"]
    vs = of_dim(qs, "speed") + of_dim(qs, "c")
    if not vs:
        return Verdict("speed", "n/a", ax)
    c = _fact(facts, "c")
    if c is None and of_dim(qs, "speed"):
        return Verdict("speed", "cant_check", ax, need="the speed of light")
    fr = max((q.value if q.dim == "c" else q.value / c[0]) for q in vs)
    nums = {"v_over_c": fr}
    if fr >= 1 and not _MASSLESS.search(text):
        return Verdict(
            "speed",
            "breaks",
            ax,
            nums,
            fix="a speed below the speed of light (v < c)",
            sources=(c[1],) if c else (),
        )
    return Verdict("speed", "holds", ax, nums, sources=(c[1],) if c else ())


def _held_by_member(sup: Verdict, mat: Verdict) -> Verdict:
    """A wire, rod or beam the materials law has checked under the load is what holds it up: support asks for
    something holding at least m·g, and a member within its strength under that same load does. Only when support
    could not name a holder and the member's load is the support's weight (or more)."""
    n, m = sup.numbers or {}, mat.numbers or {}
    load = m.get("F_N", m.get("P_N"))
    if sup.status != "cant_check" or mat.status != "holds" or "W_N" not in n or load is None:
        return sup
    if load + 1e-9 * max(1.0, n["W_N"]) < n["W_N"]:
        return sup
    nums = {**n, "held_by": m["material"]}
    if "A_m2" in m:
        nums["holds_N"] = round(m["strength_Pa"] * m["A_m2"], 3)
    return Verdict("support", "holds", sup.axiom, nums, sources=tuple(sup.sources or ()) + tuple(mat.sources or ()))


def check(text: str, facts: dict | None = None, body: str = "Earth", reading: dict | None = None) -> dict:
    """Every check on a make request: the whole verdict, each law's, and the values as read. Since 0145's step 2,
    the laws read the numbers' roles and the guard on "holds" applies (``mowm.laws.reckon.check``); ``reading``
    gives a reader's roles in place of the rules' (``mowm.laws.given``)."""
    from mowm.laws.reckon import check as _reckon

    return _reckon(text, facts, body, reading)


def check_first(text: str, facts: dict | None = None, body: str = "Earth") -> dict:
    """0145's first reading (before step 2), kept so its one read stays reproducible."""
    facts = {**SI_FACTS, **(facts or {})}  # the host's facts add to the SI's defined constants
    qs = read(text)
    vs = [
        support(text, qs, facts, body),
        energy(text, qs, facts),
        materials(text, qs, facts, body),
        units(text, qs),
        speed(text, qs, facts),
    ]
    vs[0] = _held_by_member(vs[0], vs[2])
    applied = [v for v in vs if v.status != "n/a"]
    if any(v.status == "breaks" for v in vs):
        whole = "breaks"
    elif any(v.status == "cant_check" for v in applied):
        whole = "cant_check"
    elif any(v.status == "holds" and v.law != "units" for v in applied):
        whole = "holds"
    else:
        whole = "cant_check"
    return {
        "verdict": whole,
        "body": body,
        "laws": vs,
        "need": [v.need for v in applied if v.status == "cant_check"]
        or (["a quantity a law can check"] if whole == "cant_check" else []),
    }
