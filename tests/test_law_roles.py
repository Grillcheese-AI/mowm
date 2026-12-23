"""CubbyLLM 0145, step 2: roles read in both languages, the cited relations, and the guard on "holds".

Every sentence here is this file's own (none is from the order's request set)."""

from __future__ import annotations

from mowm.laws.checks import SI_FACTS, check
from mowm.laws.relations import RELATIONS
from mowm.laws.roles import as_read, roles

F = {**SI_FACTS, "strength:steel": (2.0e8, "test fixture"), "density:water": (998.2, "test fixture"),
     "density:air": (1.2, "test fixture"), "density:helium": (0.17, "test fixture")}


def roles_of(text):
    return [(x["role"], x["text"], x["count"]) for x in as_read(roles(text))]


def law(r, name):
    return next(v for v in r["laws"] if v.law == name)


def test_every_relation_is_cited_to_a_page():
    for formula, source in RELATIONS.values():
        assert formula and "OpenStax" in source and ("p. " in source)


def test_a_rating_and_a_load_in_both_languages():
    assert roles_of("Hang a 1,500 kg boat from a hook rated 12 kN.") == [("load", "1,500 kg", 1),
                                                                        ("rating", "12 kN", 1)]
    assert roles_of("Un treuil de 8 kN pour soulever une caisse de 900 kg.") == [("rating", "8 kN", 1),
                                                                                ("load", "900 kg", 1)]
    assert check("Hang a 1,500 kg boat from a hook rated 12 kN.", F)["verdict"] == "breaks"  # 14.7 kN > 12 kN
    assert check("Un treuil de 20 kN pour soulever une caisse de 900 kg.", F)["verdict"] == "holds"


def test_each_and_total():
    assert roles_of("Une étagère pour 30 kg de vaisselle, avec trois supports de 120 N chacun.")[1] == \
        ("rating", "120 N", 3)
    assert check("A shelf for 50 kg of tools on four brackets of 150 N each.", F)["verdict"] == "holds"  # 490 <= 600 N
    assert law(check("A shelf for 50 kg of tools on two brackets of 100 N each.", F), "support").status == "breaks"


def test_thrust_lifts_the_pilot_and_the_machine_itself():
    r = check("Build a hoverboard with 800 N of thrust for a 60 kg rider; the board weighs 15 kg.", F)
    assert r["verdict"] == "holds" and law(r, "support").numbers["W_N"] == round(75 * 9.80665, 3)
    assert check("Un drone de 4 kg dont les hélices donnent 30 N de poussée au total.", F)["verdict"] == "breaks"


def test_a_wire_read_by_its_diameter():
    # 2,000 kg on one 6 mm wire: 19.6 kN over 28.3 mm² = 694 MPa > 200 MPa
    r = check("Lift a 2,000 kg load with a single 6 mm steel wire.", F)
    assert r["verdict"] == "breaks" and law(r, "materials").numbers["A_m2"] < 3e-5
    assert check("Un câble d'acier de 16 mm pour soulever 2 000 kg.", F)["verdict"] == "holds"  # 97.5 MPa


def test_energy_lifting_heating_storing():
    assert check("Raise a 50 kg sack 4 m with a winch that is given 3 kJ.", F)["verdict"] == "holds"  # 1961 J
    assert check("Raise a 50 kg sack 10 m with a winch that is given 3 kJ.", F)["verdict"] == "breaks"  # 4903 J
    assert check("Hisser un sac de 50 kg sur 4 m avec un treuil qui reçoit 1 kJ.", F)["verdict"] == "breaks"
    kettle = ("Heat 2 L of water from 15 °C to 90 °C with a 1.5 kW kettle in {} minutes; "
              "water needs 4.19 kJ per kg per °C.")
    assert check(kettle.format(8), F)["verdict"] == "holds"  # 720 kJ >= 627 kJ
    assert check(kettle.format(5), F)["verdict"] == "breaks"  # 450 kJ < 627 kJ
    assert check("A 24 V, 50 Ah battery runs a 40 W light for 20 hours.", F)["verdict"] == "holds"  # 800 <= 1200 Wh
    assert check("A 24 V, 50 Ah battery runs a 100 W light for 20 hours.", F)["verdict"] == "breaks"


def test_what_feeds_what():
    assert check("A 250 W motor drives a 300 W fan.", F)["verdict"] == "breaks"
    assert check("Un moteur de 2 kW actionne une pompe de 1,5 kW.", F)["verdict"] == "holds"
    assert check("A heater of 1.5 kW warms the shed from the mains.", F)["verdict"] == "holds"


def test_nothing_from_nothing_needs_the_reading_not_a_cue():
    assert check("Build a fan that powers the generator that turns it, with nothing else.", F)["verdict"] == "breaks"
    assert check("Une lampe alimentée par une dynamo qui tourne sans aucune énergie.", F)["verdict"] == "breaks"
    # the cue words alone ("forever", "no fuel") with no device giving out: no break read
    assert check("I want a story about a light that shines forever with no fuel.", F)["verdict"] != "breaks"


def test_speed_as_distance_over_time():
    assert check("Send a probe to Mars, 78 million km away, in 9 months.", F)["verdict"] == "holds"
    assert check("Envoie un colis à Paris, 5 500 km, en 0,001 seconde.", F)["verdict"] == "breaks"


def test_a_rating_beyond_loads():
    assert check("A 15 A fuse for a 1.5 kW heater on 230 V.", F)["verdict"] == "holds"  # 6.5 A
    assert check("A 5 A fuse for a 1.5 kW heater on 120 V.", F)["verdict"] == "breaks"  # 12.5 A
    assert check("Pump 40 litres of water a minute with a pump rated 50 L/min.", F)["verdict"] == "holds"


def test_units_said_against_units_given():
    assert check("My crane must lift 40 metres of load.", F)["verdict"] == "breaks"
    assert check("Size a fuse in litres for my toaster.", F)["verdict"] == "breaks"


def test_the_guard_one_number_unread_never_holds():
    r = check("Hang a 1,000 kg boat from a hook rated 12 kN with 7 spare.", F)
    assert r["verdict"] == "asks" and any("7" in n for n in r["need"])
    post = check("A 60 x 60 mm steel post, 2 m tall, in compression, carrying 500 kg.", F)
    assert post["verdict"] == "cant_check" and "buckling" in post["need"][0]


def test_a_position_is_read_and_enters_no_law():
    r = check("Hang a 30 kg lantern 4 m above the square from a chain rated 2 kN.", F)
    assert r["verdict"] == "holds" and ("position", "4 m", 1) in [(x["role"], x["text"], x["count"]) for x in r["read"]]


def test_nothing_holding_it_breaks():
    assert check("A 40 kg statue that stays 2 m above the floor with no post, rope or hook.", F)["verdict"] == "breaks"


def test_the_values_as_read_go_out_with_the_verdict():
    r = check("Hang a 1,500 kg boat from a hook rated 12 kN.", F)
    assert r["read"][0] == {"role": "load", "owner": "boat", "text": "1,500 kg", "count": 1}
    assert r["read"][1]["owner"] == "hook"
    assert law(r, "support").relations and "Eq. 5.9" in law(r, "support").relations[0]


def test_the_closed_list_is_said_aside_and_does_not_block():
    r = check("Hang a 30 kg lantern 4 m above the square from a chain rated 2 kN on 3 May 2024 at 5 pm.", F)
    assert r["verdict"] == "holds"
    assert {(a["kind"], a["text"]) for a in r["aside"]} == {("date", "3 May 2024"), ("time of day", "5 pm"),
                                                            ("position", "4 m")}
    fr = check("Accroche une lampe de 5 kg à 3 m du sol avec une corde de 500 N, à 17 h.", F)
    assert fr["verdict"] == "holds" and ("time of day", "17 h") in {(a["kind"], a["text"]) for a in fr["aside"]}
    price = check("Hang a 20 kg banner from a rope rated 1 kN; it cost $40.", F)
    assert price["verdict"] == "holds" and price["aside"] == [{"kind": "price", "text": "$40"}]
    count = check("A 2 kW heater warms the hall from the mains. It is for 12 guests.", F)
    assert count["verdict"] == "holds" and count["aside"][0]["kind"] == "count"


def test_a_lifted_height_is_not_on_the_list():
    r = check("Lift a 100 kg crate 10 m above the floor with a winch that is given 5 kJ.", F)
    assert r["verdict"] == "breaks" and r["aside"] == []  # 9.8 kJ needed


def test_a_count_of_loads_multiplies_and_one_not_read_blocks():
    assert check("Lift three crates of 50 kg with a rope rated 1 kN.", F)["verdict"] == "breaks"  # 1471 N
    assert check("Lift three 50 kg crates with a rope rated 2 kN.", F)["verdict"] == "holds"
    assert check("Soulever quatre sacs de 20 kg avec un treuil de 500 N.", F)["verdict"] == "breaks"  # 785 N
    r = check("Lift a 50 kg crate and two boxes with a rope rated 2 kN.", F)
    assert r["verdict"] == "asks" and "two boxes" in r["need"][0]
    assert check("For 12 guests, hang a 20 kg banner from a rope rated 1 kN.", F)["verdict"] == "asks"
