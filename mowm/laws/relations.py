# mowm/laws/relations.py
"""The elementary relations the law checks compute with, each from a physics text, cited (CubbyLLM 0145, step 2).

Cowork, 2026-12-23, 15:24: "write each law's elementary relations from a physics text's list, with the source
cited". The text: OpenStax, *University Physics* (2016), volumes 1 to 3 (CC BY-NC-SA 4.0; cited, nothing copied),
each relation read off its printed page: the section, the equation's number, and the page as printed. A check
names the relations it used (``Verdict.relations``), so a reply's audit view shows where each came from.

The functions are the relations themselves, in SI. None holds a value: every constant and material value is the
caller's fact, with its source.
"""

from __future__ import annotations

import math

_V1 = "OpenStax, University Physics Volume 1 (2016)"
_V2 = "OpenStax, University Physics Volume 2 (2016)"
_V3 = "OpenStax, University Physics Volume 3 (2016)"

RELATIONS = {
    "weight": ("w = m g", f"{_V1}, §5.4 Mass and Weight, Eq. 5.9, p. 212"),
    "potential energy": ("U(y) = m g y + const.", f"{_V1}, §8.1 Potential Energy of a System, Eq. 8.5, p. 344"),
    "kinetic energy": ("K = ½ m v²", f"{_V1}, §7.2 Kinetic Energy, Eq. 7.6, p. 320"),
    "power": ("P_ave = ΔW / Δt; constant power: W = P Δt", f"{_V1}, §7.4 Power, Eq. 7.10 and the text after Eq. 7.11, p. 328"),
    "heat": ("Q = m c ΔT", f"{_V2}, §1.4 Heat Transfer, Specific Heat, and Calorimetry, Eq. 1.5, p. 18"),
    "electric power": ("P = I V", f"{_V2}, §9.5 Electrical Energy and Power, Eq. 9.12, p. 386"),
    "first law": ("ΔE_int = Q − W", f"{_V2}, §3.3 First Law of Thermodynamics, Eq. 3.7, p. 110"),
    "efficiency": ("e = W / Q_h = 1 − Q_c / Q_h", f"{_V2}, §4.2 Heat Engines, Eq. 4.2, p. 139"),
    "equilibrium": ("Σ F_k = 0", f"{_V1}, §12.1 Conditions for Static Equilibrium, Eq. 12.2, p. 554"),
    "tensile stress": ("tensile stress = F⊥ / A (compressive: the same)", f"{_V1}, §12.3 Stress, Strain, and Elastic Modulus, Eq. 12.34, p. 577"),
    "average speed": ("average speed = total distance / elapsed time", f"{_V1}, §3.2 Instantaneous Velocity and Speed, Eq. 3.5, p. 105"),
    "speed of light": ("No object with mass can attain the speed of light.", f"{_V3}, §5.9 Relativistic Energy, p. 213"),
}
# Two the checks use that the text gives as geometry, not as a numbered relation: a round section's area and a
# rectangle's. They are named so a verdict still says what it computed.
GEOMETRY = {
    "circle area": "A = π d² / 4",
    "rectangle area": "A = b h",
}


def weight(m: float, g: float) -> float:
    return m * g


def potential(m: float, g: float, h: float) -> float:
    return m * g * h


def kinetic(m: float, v: float) -> float:
    return 0.5 * m * v * v


def work_of(p: float, t: float) -> float:
    return p * t


def heat(m: float, c: float, d_t: float) -> float:
    return m * c * d_t


def electric_power(i: float, v: float) -> float:
    return i * v


def stress(f: float, a: float) -> float:
    return f / a


def circle_area(d: float) -> float:
    return math.pi * d * d / 4


def average_speed(d: float, t: float) -> float:
    return d / t


def cite(*names: str) -> tuple:
    """The relations' citations, in the order named (a check's ``relations``)."""
    return tuple(f"{n}: {RELATIONS[n][0]} ({RELATIONS[n][1]})" if n in RELATIONS else f"{n}: {GEOMETRY[n]}"
                 for n in names)
