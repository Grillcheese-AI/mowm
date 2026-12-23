# mowm/laws/attest.py
"""Guard rule 1 (CubbyLLM 0145; Cowork, 2026-12-23, 17:16): "a unit suggests a role, the sentence decides it".

A number keeps the role its reader gave it only when a word of the sentence attests that role, from the role's
closed list below. With no attesting word, the role is withdrawn: the number is unread, and the reply names it
(it couldn't be checked) instead of letting a law that holds for nearly any value vouch for it (the second read's
s097: "Tighten the wheel bolts to 50 km/h", a torque read as a speed, and v < c held).

This sits on the guard's side (``reckon.check`` runs it on any reader's roles), so it holds for this reader and for
a trained one. The lists are closed: a role absent from ``ATTEST`` is one its reader only ever gives from the words
around it (a fuse's rating, a supply's voltage), so the sentence has already attested it.
"""
from __future__ import annotations

import re

from mowm.laws.roles import _TRAVEL, DEVICE, HOLDER, MEMBER

_HOLDING = (r"hang\w*|hold\w*|carr(?:y|ies|ying)|support\w*|bear\w*|lift\w*|rais\w+|hoist\w*|haul\w*|tow\w*|"
            r"pull\w*|suspend\w*|mount\w*|put up|weigh\w*|weight|load\w*|mass|heavy|"
            r"accroch\w*|suspend\w*|port\w+|ten\w+|soutien\w*|soulev\w*|soulèv\w*|hiss\w*|pèse|poids|charge\w*|masse|"
            r"lourd\w*|remorqu\w*|tir\w+")
_MADE = (r"bridges?|ponts?|shel(?:f|ves)|étagères?|platforms?|plateformes?|tables?|chairs?|chaises?|benches|bancs?|"
         r"swings?|balançoires?|ladders?|échelles?|decks?|terrasses?|balcon\w*|floors?|planchers?|lifts?|elevators?|"
         r"ascenseurs?|hammocks?|hamacs?|towers?|tours?|frames?|racks?|trailers?|remorques?|carts?|chariots?|"
         r"stools?|tabourets?|beds?|lits?|cranes?|grues?|drones?|balloons?|ballons?|boats?|bateaux?|cars?|"
         r"voitures?|trucks?|camions?|vans?")
_MOTION = (r"move\w*|go(?:es|ing)?|driv\w+|rid\w+|run\w*|spin\w*|rotat\w+|orbit\w*|cross\w*|cruis\w+|launch\w*|"
           r"accelerat\w+|speed\w*|rac\w+|sail\w*|fir(?:e|es|ed|ing)|shoot\w*|throw\w*|hurl\w*|fly|flies|flying|"
           r"travel\w*|reach\w*|send\w*|deliver\w*|cover\w*|get \w+ to|from \w+ to|arriv\w+|trip|journey|commute|"
           r"roul\w+|tourn\w+|circul\w+|déplac\w+|fil(?:e|er)|lanc\w+|accélér\w+|vitesse|navig\w+|vol\w*|"
           r"voyag\w+|atteind\w+|atteint|envoi\w*|envoy\w+|livr\w+|parcour\w+|trajet|vers|jusqu'à")
_LIFTW = r"lift\w*|thrust|poussée|portance|buoyan\w*|rotors?|propell\w+|hélices?|float\w*|hover\w*|fly|flies|vol\w*"
_SIZE = (r"diameters?|thick\w*|wide|width|sections?|cross|gauge|across|long|length|tall|high|height|deep|depth|"
         r"diamètres?|épais\w*|larg\w*|longueur|long|haut\w*|profond\w*|[x×]")
_TIME = (r"in|for|within|over|takes?|taking|during|lasts?|until|after|every|per|run\w*|en|pendant|durant|dure\w*|"
         r"chaque|par|sur|tient|garde\w*|keep\w*")
_ENERGY = (r"giv\w+|given|stor\w+|holds?|energy|capacity|charg\w+|supply|supplies|fed|feeds?|"
           r"énergie|stock\w+|fourni\w*|donn\w+|capacité|batter\w+|piles?|accumulat\w+|packs?")


def _rx(*parts: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.I)


ATTEST = {
    "load": _rx(_HOLDING, HOLDER, MEMBER, _MADE, _MOTION, _LIFTW),
    "body": _rx(_MOTION),
    "rating": _rx(r"rated|rating|good for|up to|capacity|max\w*|limit\w*|safe\w*|holds?|bear\w*|prévu\w*|"
                  r"nominal\w*|résist\w*|support\w*|porte\w*|tient|each|chacun\w*", HOLDER, MEMBER, _MADE),
    "lift": _rx(_LIFTW),
    "lift per volume": _rx(_LIFTW, r"each|per|par|chaque"),
    "speed": _rx(_MOTION),
    "distance": _rx(_MOTION, r"distance|far|away|long|route|loin|km of"),
    "duration": _rx(_TIME),
    "lift height": _rx(_HOLDING, r"up|high|height|above|hauteur|haut|monter|mont\w+|above|over|drop\w*|fall\w*"),
    "diameter": _rx(_SIZE, MEMBER),
    "section": _rx(_SIZE, MEMBER),
    "member length": _rx(_SIZE, MEMBER),
    "power": _rx(DEVICE, r"power\w*|watts?|consum\w+|draw\w*|output|puissance|consomm\w+|motor|heater|element|"
                         r"appliance|device|machine|dryer|cooker|oven|stove|four|appareil"),
    "power in": _rx(DEVICE, r"power\w*|draw\w*|consum\w+|in|takes?|input|absorb\w*|consomm\w+|entr\w+"),
    "power out": _rx(DEVICE, r"power\w*|gives?|output|out|deliver\w*|produc\w+|sort\w*|fourni\w*|produi\w+"),
    "energy in": _rx(_ENERGY, DEVICE),
    "energy": _rx(_ENERGY, DEVICE),
    "store": _rx(_ENERGY),
    "volume": _rx(r"tanks?|fill\w*|hold\w*|capacity|contain\w*|of|de|d'|litres?|liters?|cuve\w*|réservoir\w*|rempl\w+"),
    "current": _rx(r"current|amps?|draw\w*|fuse\w*|courant|fusible\w*|breaker\w*|disjonct\w*|wire|câble|fil"),
}


def attest(rd) -> list[str]:
    """Withdraws every role no word of the sentence attests; returns the numbers so made unread."""
    out = []
    for x in rd.roles:
        rx = ATTEST.get(x.role)
        travel = x.role in ("speed", "distance", "body", "load") and _TRAVEL.search(rd.text)  # the reader's travel cue
        if x.role and rx is not None and not (x.owner and x.role.startswith("power")) and not travel \
                and not rx.search(rd.text):
            out.append(x.q.text)
            x.role = ""
    rd.unread += [t for t in out if t not in rd.unread]
    return out
