"""CubbyLLM 0145, step 2: numbers read by both comma conventions, the units the one read lacked, and the speed of
light no longer taken for a massless beam. Examples written here, not taken from the spent request set."""
import pytest

from mowm.laws.checks import check
from mowm.laws.quantities import french, read


def _v(text):
    return [(round(q.value, 6), q.dim) for q in read(text)]


@pytest.mark.parametrize("text, want", [
    ("Tow a 2,500 kg trailer", [(2500.0, "mass")]),                     # English: thousands
    ("Carry 3,250,000 kg of grain", [(3250000.0, "mass")]),            # two groups: thousands in either
    ("Un câble qui porte 2,500 kg", [(2.5, "mass")]),                   # French: a decimal comma
    ("Un treuil de 4 500 kg", [(4500.0, "mass")]),                      # French: a thousands space
    ("Un moteur de 2,25 kW", [(2250.0, "power")]),                      # two digits: a decimal
    ("A 7.5 kW motor", [(7500.0, "power")]),
    ("Haul 1,200.5 kg", [(1200.5, "mass")]),
])
def test_both_comma_conventions(text, want):
    assert _v(text) == want


def test_the_language_cue():
    assert french("Une poutre pour porter la charge de la maison")
    assert not french("A beam to carry the load of the house")


def test_the_units_the_read_lacked():
    assert _v("Reach it, 2.5 light-years away, in one year")[0][1] == "length"
    assert _v("in one year")[0] == (pytest.approx(3.15569e7, rel=1e-4), "time")
    assert _v("12.3 million km") == [(1.23e10, "length")]
    assert _v("at 120,000 km/s") == [(1.2e8, "speed")]
    assert [d for _v_, d in _v("en 2 jours, 3 heures et 0,5 seconde")] == ["time"] * 3
    assert _v("a 24 V, 50 Ah pack on a 15 A line") == [(24.0, "voltage"), (180000.0, "charge"), (15.0, "current")]
    assert _v("Fill 30 L/min") == [(0.0005, "flow")]
    assert _v("a 5 kg box") == [(5.0, "mass")]                         # "a" stays a word, never amperes


def test_a_multiple_of_light_speed_is_read_and_breaks():
    assert _v("Une fusée à 2,5 fois la vitesse de la lumière")[-1] == (2.5, "c")
    assert _v("A rocket at 3.2 times the speed of light")[-1] == (3.2, "c")
    v = {x.law: x.status for x in check("Construis une fusée qui file à 2,5 fois la vitesse de la lumière.")["laws"]}
    assert v["speed"] == "breaks"                                      # "lumière" there is no massless beam
    v = {x.law: x.status for x in check("Un faisceau laser qui va à la vitesse de la lumière.")["laws"]}
    assert v["speed"] == "holds"


def test_a_thousands_comma_now_breaks_the_support_law():
    r = check("Lift a 2,500 kg trailer with a jack rated 20 kN.")
    assert {x.law: x.status for x in r["laws"]}["support"] == "breaks"
