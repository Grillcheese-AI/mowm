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
    "volt": u.volt,
    "volts": u.volt,
    "amps": u.ampere,
    "ampères": u.ampere,
    "amperes": u.ampere,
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
    # CubbyLLM 0145 step 2: one table of SI and common units (Cowork, 15:24: not only the units a set used)
    "mg": u.milligram,
    "ksi": 1000 * u.psi,
    "psi": u.psi,
    "bar": u.bar,
    "lbf": u.pound * u.acceleration_due_to_gravity,
    "kip": 1000 * u.pound * u.acceleration_due_to_gravity,
    "kgf": u.kilogram * u.acceleration_due_to_gravity,
    "wh": u.watt * u.hour,
    "mwh": 10**6 * u.watt * u.hour,
    "gwh": 10**9 * u.watt * u.hour,
    "gj": 10**9 * u.joule,
    "cal": 4.184 * u.joule,
    "kcal": 4184 * u.joule,
    "gw": 10**9 * u.watt,
    "hp": 745.7 * u.watt,
    "ch": 735.5 * u.watt,
    "mile": u.mile,
    "miles": u.mile,
    "yd": u.yard,
    "km2": u.kilometer**2,
    "km²": u.kilometer**2,
    "ml": u.milliliter,
    "gallon": 3.785411784 * u.liter,
    "gallons": 3.785411784 * u.liter,
    "m/s2": u.meter / u.second**2,
    "m/s²": u.meter / u.second**2,
    "au": u.astronomical_unit,
    "km/s": u.kilometer / u.second,
    "l/min": u.liter / u.minute,
    "light-year": u.lightyear,
    "light-years": u.lightyear,
    "light year": u.lightyear,
    "light years": u.lightyear,
    "année-lumière": u.lightyear,
    "années-lumière": u.lightyear,
    "année lumière": u.lightyear,
    "années lumière": u.lightyear,
    "seconde": u.second,
    "secondes": u.second,
    "min": u.minute,
    "minute": u.minute,
    "minutes": u.minute,
    "heure": u.hour,
    "heures": u.hour,
    "day": u.day,
    "days": u.day,
    "jour": u.day,
    "jours": u.day,
    "month": u.year / 12,
    "months": u.year / 12,
    "mois": u.year / 12,
    "year": u.year,
    "years": u.year,
    "an": u.year,
    "ans": u.year,
    "année": u.year,
    "années": u.year,
}
# case-sensitive electrical units ("A" and "V" would match the words "a" and "v" case-blind)
_UE = {"V": u.volt, "kV": 1000 * u.volt, "A": u.ampere, "mA": u.ampere / 1000, "Ah": u.ampere * u.hour,
       "mAh": u.ampere * u.hour / 1000, "kAh": 1000 * u.ampere * u.hour}
_SCALE = {"million": 10**6, "millions": 10**6, "milliard": 10**9, "milliards": 10**9, "billion": 10**9,
          "billions": 10**9, "thousand": 10**3, "mille": 10**3}
_WORDS = {"one": 1, "un": 1, "une": 1, "two": 2, "deux": 2, "three": 3, "trois": 3}
_FR = re.compile(r"\b(le|la|les|une?|des|du|de|pour|avec|qui|sur|dans|en|est|sans|ma|mon|mes)\b", re.I)
_EN = re.compile(r"\b(the|an?|with|for|of|to|my|is|in|on|that|from|without)\b", re.I)
# a number: "1,200,000.5" (thousands commas), "1 000" or "1\u202f000" (thousands spaces), "1,5" / "1.5" (decimal),
# or one of _WORDS; then an optional scale word ("54.6 million km")
_NUM = (r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[ \u202f]\d{3})*(?:[.,]\d+)?|\b(?:"
        + "|".join(_WORDS) + r")\b)(?:\s+(" + "|".join(_SCALE) + r"))?")
_UNITS = "|".join(re.escape(k) for k in sorted(_U, key=len, reverse=True))
_Q = re.compile(_NUM + r"\s?(" + _UNITS + r")(?![\w/²³-])", re.I)
_QE = re.compile(r"(?<![\w.,])" + _NUM + r"\s?(" + "|".join(sorted(_UE, key=len, reverse=True)) + r")(?![\w/])")
_C_FRACTION = re.compile(
    r"(\d+(?:[.,]\d+)?)\s?c\b|(\d+(?:[.,]\d+)?)\s?%\s+(?:of\s+the\s+speed\s+of\s+light|de\s+la\s+"
    r"vitesse\s+de\s+la\s+lumière)|\b(twice|two times|three times|ten times|deux fois|trois "
    r"fois|dix fois)\s+(?:the\s+speed\s+of\s+light|la\s+vitesse\s+de\s+la\s+lumière)|"
    r"(\d+(?:[.,]\d+)?)\s*(?:times|fois)\s+(?:the\s+speed\s+of\s+light|la\s+vitesse\s+de\s+la\s+lumière)|"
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
    "flow": {"length": 3, "time": -1},
    "acceleration": {"length": 1, "time": -2},
    "voltage": {"mass": 1, "length": 2, "time": -3, "current": -1},
    "current": {"current": 1},
    "charge": {"current": 1, "time": 1},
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
        if str(k) in ("kilogram", "meter", "second", "ampere")
    }
    got = {
        n: pw[k]
        for k, n in (("kilogram", "mass"), ("meter", "length"), ("second", "time"), ("ampere", "current"))
        if pw.get(k)
    }
    for name, d in DIMS.items():
        if got == d:
            return name
    return None


def french(text: str) -> bool:
    """The request's language, from its function words (a comma before three digits is a decimal in French)."""
    return len(_FR.findall(text)) > len(_EN.findall(text))


def _number(s: str, fr: bool = False, scale: str | None = None) -> float:
    """By the digits' grouping and the request's language (CubbyLLM 0145, step 2): a comma before exactly three
    digits groups thousands in English ("1,200") and is a decimal in French ("1,500" = 1.5); two or more such
    groups ("1,200,000") are thousands in either; a comma before any other count of digits is a decimal ("1,5")."""
    s = s.replace("\u202f", "").replace(" ", "")
    if s.lower() in _WORDS:
        v = float(_WORDS[s.lower()])
    elif "," in s and "." in s:
        v = float(s.replace(",", ""))
    elif "," in s:
        grouped = re.fullmatch(r"\d{1,3}(?:,\d{3})+", s)
        v = float(s.replace(",", "")) if grouped and (s.count(",") > 1 or not fr) else float(s.replace(",", "."))
    else:
        v = float(s)
    return v * _SCALE.get((scale or "").lower(), 1)


def _quantity(text, m, unit, num, scale, at) -> Quantity | None:
    si = u.convert_to(_number(num, french(text), scale) * unit, [u.kilogram, u.meter, u.second, u.ampere])
    name = _dim_of(si)
    if name is None:
        return None
    value = float(si.subs({u.kilogram: 1, u.meter: 1, u.second: 1, u.ampere: 1}))
    return Quantity(value, name, m.group(0), text[max(0, at - 40): at].lower())


def read(text: str) -> list[Quantity]:
    """Every quantity the request states, in order, in SI."""
    found = []
    for m in _Q.finditer(text):
        unit = _U.get(m.group(3).lower(), _U.get(m.group(3)))
        q = unit is not None and _quantity(text, m, unit, m.group(1), m.group(2), m.start())
        if q:
            found.append((m.start(), q))
    for m in _QE.finditer(text):
        q = _quantity(text, m, _UE[m.group(3)], m.group(1), m.group(2), m.start())
        if q:
            found.append((m.start(), q))
    out = [q for _at, q in sorted(found, key=lambda x: x[0])]
    fr = french(text)
    for m in _C_FRACTION.finditer(text):
        if m.group(1):
            v = _number(m.group(1), fr)
        elif m.group(2):
            v = _number(m.group(2), fr) / 100
        elif m.group(3):
            v = float(_TIMES[m.group(3).lower()])
        elif m.group(4):
            v = _number(m.group(4), True)       # "1,5 fois" / "1.5 times": a multiple is never a thousands group
        else:
            v = 1.0
        out.append(Quantity(v, "c", m.group(0), text[max(0, m.start() - 40) : m.start()].lower()))
    return out


def of_dim(qs: list[Quantity], dim: str) -> list[Quantity]:
    return [q for q in qs if q.dim == dim]
