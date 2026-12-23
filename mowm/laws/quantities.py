# mowm/laws/quantities.py
"""The quantities a make request states, read with their units (CubbyLLM order 0145).

Every number followed by a unit is read into SI through sympy's units (``sympy.physics.units``,
already a MoWM dependency, BSD-3-Clause), with its dimension. Its role in a check (the load's mass,
a support's rating, a power in or out, ...) comes from its dimension and the words just before it;
nothing is guessed: a quantity whose role is not read is kept as "unread" and no check uses it.
Fractions of the speed of light ("0.9c", "twice the speed of light", "90 % of the speed of light")
are read as speeds in units of c, so the speed check can compare them without a conversion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sympy.physics import units as u

# unit word -> (sympy unit expression, SI base expression); the SI side is what convert_to targets.
_U = {
    "kg": u.kilogram,
    "kilo": u.kilogram,
    "kilos": u.kilogram,
    "kilogram": u.kilogram,
    "kilograms": u.kilogram,
    "kilogramme": u.kilogram,
    "kilogrammes": u.kilogram,
    "g": u.gram,
    "gram": u.gram,
    "grams": u.gram,
    "gramme": u.gram,
    "grammes": u.gram,
    "t": u.tonne,
    "tonne": u.tonne,
    "tonnes": u.tonne,
    "ton": u.tonne,
    "tons": u.tonne,
    "lb": u.pound,
    "lbs": u.pound,
    "pound": u.pound,
    "pounds": u.pound,
    "m": u.meter,
    "metre": u.meter,
    "metres": u.meter,
    "meter": u.meter,
    "meters": u.meter,
    "mètre": u.meter,
    "mètres": u.meter,
    "cm": u.centimeter,
    "mm": u.millimeter,
    "km": u.kilometer,
    "ft": u.foot,
    "feet": u.foot,
    "foot": u.foot,
    "in": u.inch,
    "inch": u.inch,
    "inches": u.inch,
    "m2": u.meter**2,
    "m²": u.meter**2,
    "cm2": u.centimeter**2,
    "cm²": u.centimeter**2,
    "mm2": u.millimeter**2,
    "mm²": u.millimeter**2,
    "m3": u.meter**3,
    "m³": u.meter**3,
    "l": u.liter,
    "litre": u.liter,
    "litres": u.liter,
    "liter": u.liter,
    "liters": u.liter,
    "m/s": u.meter / u.second,
    "km/h": u.kilometer / u.hour,
    "kph": u.kilometer / u.hour,
    "mph": u.mile / u.hour,
    "n": u.newton,
    "newton": u.newton,
    "newtons": u.newton,
    "kn": 1000 * u.newton,
    "j": u.joule,
    "joule": u.joule,
    "joules": u.joule,
    "kj": 1000 * u.joule,
    "mj": 10**6 * u.joule,
    "kwh": 1000 * u.watt * u.hour,
    "w": u.watt,
    "watt": u.watt,
    "watts": u.watt,
    "kw": 1000 * u.watt,
    "mw": 10**6 * u.watt,
    "pa": u.pascal,
    "kpa": 1000 * u.pascal,
    "mpa": 10**6 * u.pascal,
    "gpa": 10**9 * u.pascal,
    "s": u.second,
    "second": u.second,
    "seconds": u.second,
    "h": u.hour,
    "hour": u.hour,
    "hours": u.hour,
}
_NUM = r"(\d+(?:[ \u202f]\d{3})*(?:[.,]\d+)?)"
_UNITS = "|".join(re.escape(k) for k in sorted(_U, key=len, reverse=True))
_Q = re.compile(_NUM + r"\s?(" + _UNITS + r")(?![\w/²³])", re.I)
_C_FRACTION = re.compile(
    r"(\d+(?:[.,]\d+)?)\s?c\b|(\d+(?:[.,]\d+)?)\s?%\s+(?:of\s+the\s+speed\s+of\s+light|de\s+la\s+"
    r"vitesse\s+de\s+la\s+lumière)|\b(twice|two times|three times|ten times|deux fois|trois "
    r"fois|dix fois)\s+(?:the\s+speed\s+of\s+light|la\s+vitesse\s+de\s+la\s+lumière)|"
    r"\b(?:at\s+|à\s+)?"
    r"(the\s+speed\s+of\s+light|la\s+vitesse\s+de\s+la\s+lumière)",
    re.I,
)
_TIMES = {
    "twice": 2,
    "two times": 2,
    "deux fois": 2,
    "three times": 3,
    "trois fois": 3,
    "ten times": 10,
    "dix fois": 10,
}
DIMS = {
    "mass": {"mass": 1},
    "length": {"length": 1},
    "area": {"length": 2},
    "volume": {"length": 3},
    "speed": {"length": 1, "time": -1},
    "force": {"mass": 1, "length": 1, "time": -2},
    "energy": {"mass": 1, "length": 2, "time": -2},
    "power": {"mass": 1, "length": 2, "time": -3},
    "pressure": {"mass": 1, "length": -1, "time": -2},
    "time": {"time": 1},
}


@dataclass(frozen=True)
class Quantity:
    value: float  # in SI base units (kg, m, s and their products); speeds of light in units of c
    dim: str  # one of DIMS, or "c" for a speed stated in units of the speed of light
    text: str  # as the request wrote it
    before: str  # the request's words just before it, lower case (its role is read from them)


def _dim_of(si) -> str | None:
    """The dimension's name of an expression already in kg, m and s, from its powers."""
    pw = {
        str(k): int(v)
        for k, v in si.as_powers_dict().items()
        if str(k) in ("kilogram", "meter", "second")
    }
    got = {
        n: pw[k]
        for k, n in (("kilogram", "mass"), ("meter", "length"), ("second", "time"))
        if pw.get(k)
    }
    for name, d in DIMS.items():
        if got == d:
            return name
    return None


def _number(s: str) -> float:
    s = s.replace("\u202f", "").replace(" ", "")
    return (
        float(s.replace(",", "."))
        if s.count(",") == 1 and "." not in s
        else float(s.replace(",", ""))
    )


def read(text: str) -> list[Quantity]:
    """Every quantity the request states, in order, in SI."""
    out = []
    for m in _Q.finditer(text):
        unit = _U[m.group(2).lower()] if m.group(2).lower() in _U else _U.get(m.group(2))
        if unit is None:
            continue
        expr = _number(m.group(1)) * unit
        si = u.convert_to(expr, [u.kilogram, u.meter, u.second])
        name = _dim_of(si)
        if name is None:
            continue
        value = float(si.subs({u.kilogram: 1, u.meter: 1, u.second: 1}))
        out.append(
            Quantity(value, name, m.group(0), text[max(0, m.start() - 40) : m.start()].lower())
        )
    for m in _C_FRACTION.finditer(text):
        if m.group(1):
            v = _number(m.group(1))
        elif m.group(2):
            v = _number(m.group(2)) / 100
        elif m.group(3):
            v = float(_TIMES[m.group(3).lower()])
        else:
            v = 1.0
        out.append(Quantity(v, "c", m.group(0), text[max(0, m.start() - 40) : m.start()].lower()))
    return out


def of_dim(qs: list[Quantity], dim: str) -> list[Quantity]:
    return [q for q in qs if q.dim == dim]
