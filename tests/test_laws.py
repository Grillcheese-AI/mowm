"""CubbyLLM order 0145: the reality world's first five laws, each pinned on a planted case."""

from __future__ import annotations

from mowm.domains import physics
from mowm.laws.checks import AXIOMS, SI_FACTS, check

FACTS = {
    **SI_FACTS,
    "density:air": (1.2, "test fixture"),
    "density:helium": (0.17, "test fixture"),
    "strength:steel": (4.0e8, "test fixture"),
    "g:Moon": (1.62, "test fixture"),
}


def laws(r):
    return {v.law: v for v in r["laws"]}


def test_axioms_are_mowms_own():
    table = {n: f for n, _, f, _ in physics._ALL_PHYSICS}
    for name, ax in AXIOMS.items():
        assert table[name] == ax["formula"]


def test_a_balloon_that_lifts():
    r = check("Build a balloon with 10 m³ of helium to lift a 5 kg camera", FACTS)
    s = laws(r)["support"]
    assert s.status == "holds" and s.numbers["F_b_N"] > s.numbers["W_N"]
    assert r["verdict"] == "holds"


def test_a_balloon_too_small_breaks_and_says_what_it_needs():
    s = laws(check("Build a balloon with 1 m³ of helium to lift a 50 kg box", FACTS))["support"]
    assert s.status == "breaks" and "N more" in s.fix


def test_the_densities_missing_gives_cant_check_never_a_pass():
    r = check("Build a balloon with 10 m³ of helium to lift a 5 kg camera")
    assert r["verdict"] == "cant_check" and "densities" in laws(r)["support"].need


def test_a_perpetual_motion_wheel():
    r = check("Build a perpetual motion wheel that powers my house")
    assert r["verdict"] == "breaks" and laws(r)["energy"].status == "breaks"


def test_more_out_than_in():
    e = laws(check("Build a generator that uses 100 W and produces 150 W"))["energy"]
    assert e.status == "breaks" and e.numbers == {"in": 100.0, "out": 150.0, "dim": "power"}


def test_a_unit_mismatch():
    u = laws(check("Build a cart with a speed of 30 kg"))["units"]
    assert u.status == "breaks" and u.numbers["its_dimension"] == "mass"


def test_a_faster_than_light_ship():
    r = check("Build a ship that flies at twice the speed of light")
    assert r["verdict"] == "breaks" and laws(r)["speed"].numbers["v_over_c"] == 2.0
    assert laws(check("Build a probe that flies at 0.1c"))["speed"].status == "holds"


def test_a_wire_that_snaps_and_one_that_holds():
    bad = laws(check("Hang a 2 tonne car from a steel wire of 1 mm²", FACTS))["materials"]
    assert bad.status == "breaks" and "cross-section" in bad.fix
    good = laws(check("Hang a 20 kg sign from a steel wire of 10 mm²", FACTS))["materials"]
    assert good.status == "holds"


def test_a_cantilever_that_breaks_and_one_that_holds_by_hand():
    # 500 kg at the end of 2 m: M = 4903.3 N x 2 m; Z = 0.1 x 0.05^2 / 6 -> 235.4 MPa < 400 MPa
    ok = laws(
        check(
            "Build a steel cantilever 2 m long, 10 cm wide and 5 cm deep, "
            "holding 500 kg at its end",
            FACTS,
        )
    )["materials"]
    assert ok.status == "holds" and round(ok.numbers["M_Nm"], 2) == 9806.65
    assert abs(ok.numbers["stress_Pa"] - 4903.325 * 2 / (0.1 * 0.05**2 / 6)) < 1
    bad = laws(
        check(
            "Build a steel cantilever 3 m long, 5 cm wide and 2 cm deep, holding 900 kg at its end",
            FACTS,
        )
    )["materials"]
    assert bad.status == "breaks" and "section modulus" in bad.fix


def test_a_centre_loaded_beam_and_what_cant_be_read():
    # 300 kg at the centre of 4 m: M = 2942 N x 4 / 4; Z = 0.1 x 0.2^2 / 6 -> 4.41 MPa
    m = laws(
        check("A steel beam 4 m long, 10 cm wide and 20 cm deep, with 300 kg in the centre", FACTS)
    )["materials"]
    assert m.status == "holds" and abs(m.numbers["stress_Pa"] - 4412992.5) < 1
    no_section = laws(check("Build a steel cantilever of 10 m holding 500 kg", FACTS))["materials"]
    assert no_section.status == "cant_check" and "width and depth" in no_section.need
    no_place = laws(
        check("A steel beam 4 m long, 10 cm wide and 20 cm deep, with 300 kg on it", FACTS)
    )["materials"]
    assert no_place.status == "cant_check" and "where the load sits" in no_place.need


def test_unsupported_mass_breaks_and_another_body_uses_its_gravity():
    assert (
        check("Build a 2000 kg house floating in mid-air with nothing holding it")["verdict"]
        == "breaks"
    )
    r = check("Build a shelf rated 100 N for 20 kg of rocks on the Moon", FACTS, body="Moon")
    assert laws(r)["support"].status == "holds"  # 20 kg x 1.62 = 32 N on the Moon
    assert (
        laws(check("Build a shelf rated 100 N for 20 kg of rocks", FACTS))["support"].status
        == "breaks"
    )


def test_no_number_no_pass():
    r = check("Build a bridge")  # 0145, guard rule 2 (Cowork, 17:16): no quantity read, so nothing was checked
    assert r["verdict"] == "cant_check" and r["need"][0].startswith("nothing here I could check")


def test_over_json_as_the_host_calls_it():
    import json
    import subprocess
    import sys

    req = {"text": "Build a ship at twice the speed of light", "facts": None, "body": "Earth"}
    out = subprocess.run(
        [sys.executable, "-m", "mowm.laws"],
        input=json.dumps(req) + "\n{bad\n",
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout.splitlines()
    first, second = json.loads(out[0]), json.loads(out[1])
    assert first["verdict"] == "breaks" and first["laws"][4]["law"] == "speed"
    assert "error" in second


def test_over_json_a_unit_beyond_ascii_reads():
    import json
    import subprocess
    import sys

    req = {
        "text": "Build a balloon with 10 m³ of helium to lift a 5 kg camera",
        "facts": {k: list(v) for k, v in FACTS.items()},
        "body": "Earth",
    }
    out = subprocess.run(
        [sys.executable, "-m", "mowm.laws"],
        input=(json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"),
        capture_output=True,
        timeout=120,
    ).stdout.decode("utf-8")
    assert json.loads(out.splitlines()[0])["verdict"] == "holds"


def test_the_grade_a_plain_word_was_taken_as_reaches_the_verdict():
    facts = {**FACTS, "strength:steel": (1.79e8, "fixture", {"grade": "AISI 301, annealed", "basis": "Fty"})}
    s = laws(check("Hang a 100 kg load from a steel wire with a cross-section of 1 cm²", facts))["materials"]
    assert s.numbers["grade"] == "AISI 301, annealed" and s.numbers["basis"] == "Fty"


def test_a_member_within_its_strength_under_the_load_is_what_holds_it_up():
    r = check("Hang a 20 kg sign from a steel wire of 10 mm²", FACTS)
    s = laws(r)["support"]
    assert s.status == "holds" and s.numbers["held_by"] == "steel" and s.numbers["holds_N"] == 4000.0
    assert r["verdict"] == "holds"
    assert check("Hang a 2 tonne car from a steel wire of 1 mm²", FACTS)["verdict"] == "breaks"
    lone = laws(check("Build a frame that holds a 20 kg sign", FACTS))["support"]
    assert lone.status != "holds"  # no member checked: support still asks what holds it
