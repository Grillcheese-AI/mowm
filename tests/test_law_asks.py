"""Asks name the missing value as the request names its thing (CubbyLLM 0145, step 2). Sentences of my own."""
from mowm.laws.checks import SI_FACTS, check

F = {**SI_FACTS, "g:Earth": (9.80665, "SI"), "density:water": (998.2, "OpenStax v1 Table 14.2"),
     "specific heat:water": (4186.0, "OpenStax v2 Table 1.3")}


def _ask(text):
    r = check(text, F)
    assert r["verdict"] == "asks", (r["verdict"], r["need"])
    return " | ".join(r["need"])


def test_support_names_the_holder_or_the_flier():
    assert _ask("Hang a 20 kg sign from a hook.") == "what the hook is rated for"
    assert _ask("Build a winch that lifts a 200 kg boat 2 m.") == "what the winch is rated for"
    assert _ask("Build a drone that carries a 3 kg parcel.") == "the drone's lift (thrust), in newtons"
    assert _ask("Fabrique une étagère pour 40 kg de livres.") == "what the étagère is rated for"


def test_energy_names_power_time_or_store():
    assert _ask("Build a heater that warms 50 L of water from 10 °C to 60 °C.") == \
        "the heater's power and how long the heater runs"
    assert "the lift's power" in _ask("Build a lift that raises a 500 kg car 3 m in 10 s.")
    assert _ask("Make a battery pack that runs a 60 W lamp for 5 hours.") == \
        "the battery's stored energy (in Wh, or its voltage and Ah)"
    assert _ask("Build a fuse box for a 2 kW kettle on a 230 V line.") == "the fuse's rating, in amperes"


def test_the_values_once_given_are_checked():
    assert check("Build a lift with a 1 kW motor that raises a 500 kg car 3 m in 10 s.", F)["verdict"] == "breaks"
    assert check("Build a lift with a 2 kW motor that raises a 500 kg car 3 m in 10 s.", F)["verdict"] == "holds"
    hot = check("Build a heater that warms 50 L of water from 10 °C to 60 °C in 1 hour with 2 kW.", F)
    assert hot["verdict"] == "breaks"  # 10.4 MJ needed, 7.2 MJ given
    assert check("Build a fuse box with a 10 A fuse for a 3 kW kettle on a 230 V supply.", F)["verdict"] == "breaks"
    assert check("Build a fuse box with a 16 A fuse for a 3 kW kettle on a 230 V supply.", F)["verdict"] == "holds"


def test_a_carried_beam_is_not_bent():
    assert _ask("Build a crane that lifts a 2 t beam with a steel cable.") == \
        "the cable's diameter or cross-section"


def test_a_speed_of_nothing_said_to_move_is_not_read_as_a_speed():
    # the second read's one "holds" (s097): the speed role came from the unit alone; nothing moved
    r = check("Fasten the shelf screws to 30 km/h.", F)
    assert r["verdict"] == "asks" and r["unread"] == ["30 km/h"]
    assert ("speed", "30 km/h") in [(x["role"], x["text"]) for x in check("Drive the cart at 30 km/h.", F)["read"]]


def test_guard_rule_1_a_role_needs_a_word_that_attests_it():
    r = check("Set the oven dial to 40 km.", F)  # a distance with nothing travelling
    assert r["verdict"] in ("asks", "cant_check") and "40 km" in r["unread"]
    assert check("Hang a 20 kg sign from a hook rated 1 kN.", F)["verdict"] == "holds"


def test_guard_rule_2_holds_needs_a_law_run_on_a_quantity():
    r = check("A sail on the roof of a cart that pushes it along with no fuel and no battery.", F)
    assert r["verdict"] != "holds"
    nothing = check("Build me a lovely garden bench.", F)
    assert nothing["verdict"] == "cant_check" and nothing["need"][0].startswith("nothing here I could check")


def test_a_given_reading_goes_through_the_same_guard():
    t = "Hang a 20 kg sign from a hook rated 1 kN."
    good = {"quantities": [{"text": "20 kg", "role": "load", "owner": "sign"},
                           {"text": "1 kN", "role": "rating", "owner": "hook"}]}
    assert check(t, F, reading=good)["verdict"] == "holds"
    swapped = {"quantities": [{"text": "20 kg", "role": "rating", "owner": "hook"},
                              {"text": "1 kN", "role": "load", "owner": "sign"}]}
    assert check(t, F, reading=swapped)["verdict"] != "holds"
    half = {"quantities": [{"text": "20 kg", "role": "load", "owner": "sign"}]}
    r = check(t, F, reading=half)
    assert r["verdict"] != "holds" and "1 kN" in r["unread"]
    speed = {"quantities": [{"text": "20 kg", "role": "load"}, {"text": "1 kN", "role": "speed"}]}
    assert check(t, F, reading=speed)["verdict"] != "holds"  # rule 1: nothing in the sentence moves


def test_run_as_an_imperative_is_not_a_loop():
    """0145 bench, dev d0270: "on a battery ..., run a pump" read "run" as both drive and passive: a false loop."""
    assert check("For 33 hours on a battery of 160 kWh, run a 1,700 W pump.", F)["verdict"] == "holds"
    assert check("A pump run by a battery that the pump itself charges.", F)["verdict"] == "breaks"
