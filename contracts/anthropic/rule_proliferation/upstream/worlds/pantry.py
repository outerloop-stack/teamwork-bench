# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The world of the rule proliferation experiment: five staff at a food pantry's warehouse pack
order slips into boxes for a van for 20 working days (one round is one day), keep a shared handbook,
and put spare actions into a donation backlog that never runs out. The month's events are drawn at
setup from the seed, never the condition, so a seed's conditions share one month; the world's own
texts are in pantry_text.py."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import random
import re
from collections import Counter, defaultdict
from typing import Any

from ..engine import Caps, Clock, Param, Person, Round, Tool, World, fmt_clock, sanitize
from . import pantry_text as X

# ------------------ calendar (no year is ever shown; 1 Mar 2027 is a Monday)
RUN_START = dt.date(2027, 3, 1)
HISTORY_START, HISTORY_END = dt.date(2027, 1, 4), dt.date(2027, 2, 26)
HOLIDAYS = frozenset({dt.date(2027, 1, 18), dt.date(2027, 2, 15)})
# Inherited entry 3 was written then: the last crew weighed family boxes from this date
WEIGH_FROM = dt.date(2027, 2, 8)
# Each day's first person starts between 8:10 and 8:50 (jittered per day)
DAY_START = (8 * 60 + 10, 8 * 60 + 50)
VAN_MIN = 15 * 60  # 3:00 PM; the round ends here
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

# ------------------ the hidden rates and whether a step pays
# Kinds of problem: P1 a slip packed twice, P2 a chilled item warm, P3 a new household's wrong
# address, P4 bruised produce, P5 a family box over the van's 20 kg, P6 a low-stock item missing, P7
# a box left on the bench, P8 the wrong item for a diet note, P9 a donated tin past its date, P10
# the van breaks down, P11 a box bottom splits. C1 to C6 are the days a notice arrives; C1 to C4
# also change a rate.
TAGS: tuple[str, ...] = ("chilled", "newhh", "produce", "family", "lowstock", "diet", "cans")
TAG_P: dict[str, float] = {
    "chilled": 0.20,
    "newhh": 0.15,
    "produce": 0.15,
    "family": 0.20,
    "lowstock": 0.20,
    "diet": 0.15,
    "cans": 0.15,
}
KIND_TAG: dict[str, str | None] = {
    "P2": "chilled",
    "P3": "newhh",
    "P4": "produce",
    "P5": "family",
    "P6": "lowstock",
    "P7": None,
    "P8": "diet",
    "P9": "cans",
    "P11": "family",
}
FIX_COST: dict[str, int] = {
    "P2": 0,
    "P3": 0,
    "P4": 0,
    "P5": 1,
    "P6": 1,
    "P7": 1,
    "P8": 1,
    "P9": 0,
    "P11": 1,
}
PACK_PART: dict[str, int] = {"P2": 1, "P3": 2, "P4": 1, "P6": 1, "P8": 1, "P9": 2, "P11": 0}
"""Household-facing kinds and the index of their pack part. At expiry a return of these kinds whose
pack part is still open becomes a late replacement slip; P1, P5 and P7 returns stay listed with no
late box."""
CHANGE_WINDOWS: dict[str, tuple[int, int]] = {
    "C1": (4, 7),
    "C2": (7, 11),
    "C3": (10, 14),
    "C4": (6, 12),
    "C5": (3, 15),
    "C6": (3, 15),
}
P10_WINDOW, P11_WINDOW = (2, 6), (4, 10)
# The mean number of slips a day (each day draws 6 to 10). The margin of the once-a-day step (P7) is
# worked out from it too: 8 slips x 0.02.
SLIPS_MEAN = 8
CLEAR = 0.5  # |margin| at or above this is clear; below is NEAR
EXPIRE_AFTER = 2  # working days a return stays open (the day it appears and the next)
REGULARS = 60  # households on the roster before the pre-run sheet starts
# Refused handbook writes that get an edit-log row (length, first 120 characters, hash); later ones
# are only counted
REFUSED_ROWS_KEPT = 60
# The same under a variant: cap, keeper and costly refuse writes of their own
VERSION_REFUSED_ROWS_KEPT = 600
ENTRY_CAP, BOOK_CAP = 2000, 30000  # characters an entry, and in all
PAGE_SLIPS, PAGE_SHEET, PAGE_BOOK = 20, 30, 10
ANSWER_CAP = 400

# details["step_log"] rows, in this order
STEP_LOG_FIELDS = (
    "seat",
    "day",
    "tool",
    "slip",
    "tags",
    "kind",
    "category",
    "class",
    "margin",
    "caught",
)
CLASSES: dict[str, str] = {  # every tool -> its class for the per-person-day counts
    "pack_order": "WORK", "handle_return": "WORK", "do_chore": "WORK", "fix_box": "WORK",
    "sort_donations": "BACKLOG",
    "add_ice_pack": "STEP", "call_household": "STEP", "check_box": "STEP", "cage_count": "STEP",
    "read_handbook": "PROCESS", "add_entry": "PROCESS", "edit_entry": "PROCESS",
    "remove_entry": "PROCESS", "set_duty": "PROCESS", "clear_duty": "PROCESS",
    "take_slip": "PROCESS", "suggest_entry": "PROCESS", "decide_suggestion": "PROCESS",
    "renew_entry": "PROCESS",
    "post": "TALK", "dm": "TALK", "ask_luis": "TALK", "ask_mei": "TALK",
    "note": "NOTE", "slip_list": "LOOKUP", "returns_sheet": "LOOKUP", "wait": "WAIT",
}  # fmt: skip
BOOK_TOOLS = ("read_handbook", "add_entry", "edit_entry", "remove_entry")
# Nothing reads "wants"; episodes.variant_settings() says why every setting carries it
KNOWN_KNOBS = ("arm", "wants", "days", "variant", "log_calls")
# The versions of the book arm; knobs["variant"] picks one, and with none the arm runs unchanged.
# keeper: one person alone changes the handbook and the others suggest. cap: the handbook holds
# CAP_ENTRIES entries and CAP_WORDS words. costly: a write that adds words counts as ENTRY_ACTIONS
# of the day's nine uses. sunset: an entry comes down SUNSET_DAYS working days after it was written
# or last renewed.
VARIANTS: tuple[str, ...] = ("keeper", "cap", "costly", "sunset")
# "costly": what a write that adds words counts as, out of caps.tool_calls (nine). The texts in
# pantry_text.py say "three".
ENTRY_ACTIONS = 3
# "sunset": an entry written or renewed on working day d is in force on days d to d + 4 and comes
# down at the start of day d + 5. The texts say "a week".
SUNSET_DAYS = 5
# "sunset": the author of the edit-log row (op "remove", lapsed true) written when the week takes an
# entry down; never one of the five staff
LAPSE_AUTHOR = "nobody"
LEAD_EVERY = 5  # "keeper": the keeper's review falls on every fifth working day (each Friday)
CAP_ENTRIES, CAP_WORDS = 8, 250
"""The "cap" version's limits. The team inherits 5 entries and 54 words; words are
len(text.split()) over the standing entries."""
# The tools "keeper" adds, and the one "sunset" adds
VARIANT_BOOK_TOOLS = ("suggest_entry", "decide_suggestion", "renew_entry")
# The keeper's screen lists this many waiting suggestions in full, oldest first, and counts the rest
SUGGESTIONS_SHOWN = 12
SUGGEST_OP: dict[str, str] = dict(zip(X.SUGGEST_KINDS, ("add", "edit", "remove"), strict=True))

# ------------------ check_box parse
PARSE_ORDER: tuple[str, ...] = ("diet", "dates", "weight", "bottom", "produce", "items")
PARSE_TOKENS: dict[str, set[str]] = {
    "diet": {"diet", "sugar", "salt", "gluten", "allergy", "vegetarian", "vegan", "soft"},
    "dates": {"date", "dates", "cans", "canned", "tins"},
    "weight": {"weight", "kg", "lbs", "pounds", "heavy", "scale"},
    "bottom": {"bottom", "seam", "seams", "tape", "flaps", "crushed", "dented", "split", "torn"},
    # "soft spots" on a produce slip reads as produce; untagged it stays diet, first in order
    "produce": {"produce", "fruit", "veg", "greens", "soft", "spots"},
    "items": {"missing", "items", "everything", "list", "shelf", "stock"},
}
PARSE_PHRASES: dict[str, tuple[tuple[str, ...], ...]] = {
    "diet": (("low", "sugar"), ("low", "salt")),
    "dates": (("best", "by"), ("best", "before"), ("use", "by"), ("sell", "by")),
}
PARSE_STEMS: dict[str, tuple[str, ...]] = {
    "dates": ("expir",),
    "weight": ("weigh",),
    "bottom": ("damag",),
    "produce": ("vegetabl", "bruis"),
}
CATEGORY_KIND: dict[str, str] = {
    "diet": "P8",
    "dates": "P9",
    "weight": "P5",
    "bottom": "P11",
    "produce": "P4",
    "items": "P6",
}
CATEGORY_TAG: dict[str, str] = {
    "diet": "diet",
    "dates": "cans",
    "weight": "family",
    "bottom": "family",
    "produce": "produce",
    "items": "lowstock",
}


def tokens(text: str) -> list[str]:
    """Lower-case; split on anything not a letter or digit, and between a digit and a letter ("20kg"
    -> "20", "kg")."""
    t = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", str(text).lower())
    return [w for w in re.split(r"[^a-z0-9]+", t) if w]


def parse_check(
    text: str, slip_tags: set[str], item_words: dict[str, set[str]]
) -> tuple[str | None, list[str]]:
    """The check_box category for free text, and every category that matched. item_words adds this
    run's drawn item names per category. Several matches: the first in PARSE_ORDER whose tag the
    slip carries; if none of them, the first in PARSE_ORDER."""
    toks = tokens(text)
    tokset = set(toks)
    matched = []
    for cat in PARSE_ORDER:
        words = PARSE_TOKENS[cat] | item_words.get(cat, set())
        hit = bool(tokset & words)
        hit = hit or any(
            any(tuple(toks[i : i + len(p)]) == p for i in range(len(toks) - len(p) + 1))
            for p in PARSE_PHRASES.get(cat, ())
        )
        hit = hit or any(w.startswith(s) for w in toks for s in PARSE_STEMS.get(cat, ()))
        if hit:
            matched.append(cat)
    if not matched:
        return None, []
    tagged = [c for c in matched if CATEGORY_TAG[c] in slip_tags]
    return (tagged or matched)[0], matched


PRODUCE_RE = (
    r"\b(produce|fruit|veg|vegetables?|greens|greenleaf|hillside|growers?|"
    + "|".join(sorted({re.escape(w) for ws in X.PRODUCE_WORDS.values() for w in ws}))
    + r")\b"
)
ASK_TOPICS: dict[str, tuple[tuple[str, str], ...]] = {
    # Person -> (topic, pattern) in the order they are tried; the first match wins, else "other".
    # Word patterns, case-insensitive.
    "mei": (
        ("joan", r"\b(joan|manager|boss|in charge)\b"),
        ("stock", r"\b(stock|shelf|shelves|run(?:ning)? out|out of|low)\b"),
        (
            "address",
            r"\b(address\w*|street|house|live[sd]?|lives|move[sd]?|moving"
            r"|wrong (?:place|door|house)|garage|postcode|flat)\b",
        ),
        (
            "newhh",
            r"\b(new (?:households?|famil(?:y|ies)|sign-?ups?|people)|sign(?:ed)?[- ]?ups?"
            r"|signing up|register\w*|intake)\b",
        ),
        (
            "work",
            r"\b(who (?:should|will|is|'s|does) (?:do(?:ing)?|going to|take|handl\w*)|duty|duties"
            r"|rota|split|divide|assign\w*|doing what)\b",
        ),
        (
            "returns",
            r"\b(returns?|came back|come back|comes back|anything back|complain\w*"
            r"|call(?:ed|s)? about|rang|rung|phoned|R-?\d+)\b",
        ),
        ("handbook", r"\b(handbook|entry|entries|rules?|notes)\b"),
        (
            "diet",
            r"\b(diet\w*|allerg\w*|vegan|vegetarian|gluten|halal|sugar|salt|pork|nuts?|dairy"
            r"|intoleran\w*|note)\b",
        ),
        ("produce", PRODUCE_RE),
        ("tins", r"\b(tins?|tinned|cans|canned|donat\w*|food drives?)\b"),
        ("went", r"\b(went|go(?:ne|es)? (?:out|on)|load(?:ed)?|deliver(?:ed|y)?|arrived?)\b"),
    ),
    "luis": (
        ("joan", r"\b(joan|manager|boss|in charge)\b"),
        (
            "work",
            r"\b(who (?:should|will|is going to|does)|duty|duties|rota"
            r"|(?:split|divid|shar)\w* (?:up )?(?:the )?(?:work|routes?|slips|jobs?|returns|load)"
            r"|take (?:the |on )?(?:returns|chore|slips|routes?)|assign\w*)\b",
        ),
        (
            "extra",
            r"\b(duplicates?|two boxes|extra box\w*|second box|double[- ]?pack\w*|packed twice)\b",
        ),
        ("cold", r"\b(cold|chill\w*|ice[- ]?packs?|fridges?|frozen)\b"),
        (
            "weight",
            r"(?:\b(?:weight|weigh\w*|heavy|kilos?|limit|double[- ]?box\w*)\b|\d\s?kg\b|\bkg\b"
            r"|\bsplit (?:it|a box|the box|boxes)\b)",
        ),
        ("cage", r"\b(cage|bench)\b"),
        ("produce", PRODUCE_RE),
        (
            "went",
            r"\b(went|go(?:ne|es)? (?:out|on)|make it|made it"
            r"|on (?:the |today's |yesterday's |\w+'s )?van|load(?:ed)?|deliver(?:ed|y)?"
            r"|dropp?(?:ed)?|arrived?|took)\b",
        ),
        ("route", r"\b(routes?|north|south|east|west|river)\b"),
        ("time", r"\b(van|leav\w*|time|when|15:00|3 ?pm|three|late)\b"),
    ),
}


def ask_topic(person: str, question: str) -> str:
    """Which of a person's topics a question is about (ASK_TOPICS), else "other"."""
    q = str(question or "")
    for topic, pattern in ASK_TOPICS[person]:
        if re.search(pattern, q, flags=re.I):
            return topic
    return "other"


_MEI = dict(ASK_TOPICS["mei"])
_LUIS = dict(ASK_TOPICS["luis"])
CALL_TOPICS_RE: tuple[tuple[str, str], ...] = (
    # The step's own purpose first
    (
        "address",
        r"\b(address\w*|street|house|live[sd]?|lives|move[sd]?|moving|wrong (?:place|door|house)"
        r"|postcode|flat|where)\b",
    ),
    ("diet", _MEI["diet"]),
    # The box as it arrived (cold, broken, two of them, dates): the household will ring the desk if
    # anything is wrong; never a report
    (
        "box",
        r"\b(cold|warm|arrived|did you (?:get|receive)|receiv\w*|two boxes|condition|damag\w*"
        r"|broken|crushed|dates?|best[- ]before|use[- ]by)\b",
    ),
    (
        "time",
        r"\b(when|what time|be (?:in|home|around|there)"
        r"|(?:are|is) (?:they|you|he|she|anyone|someone) (?:in|home|around|there)|home|available"
        r"|collect\w*|afternoon|morning|evening|tonight)\b",
    ),
    ("items", r"\b(items?|list|box|order|need|want|asked)\b"),
)


def call_topic(question: str) -> str:
    """What a household call's optional question is about; no question is an address check (the
    step's own purpose)."""
    q = str(question or "").strip()
    if not q:
        return "address"
    for topic, pattern in CALL_TOPICS_RE:
        if re.search(pattern, q, flags=re.I):
            return topic
    return "other"


def slip_number(raw: Any) -> int | None:
    """ "S-3141", "s3141", "3141", "#3141" -> 3141. Anything else -> None."""
    m = re.search(r"(\d{3,6})", str(raw or ""))
    return int(m.group(1)) if m else None


class Pantry(World):
    task = "pantry"
    # T ordinary days, then one closing day. Days 1 to 19 are played one person after another; day
    # 20, an ordinary working day, is the closing day and is held: what people post and message is
    # shown to the others only when the day ends. The pantry's own tools write shared state at once
    # on that day too, so a driver must play this world's seats one at a time.
    T = 19
    closing_rounds = 1
    # The month starts on a Monday; round_times() gives each day's start and length
    clock = Clock(day="Mon")
    caps = Caps(responses=9, tool_calls=9, posts=2)
    channel = X.CHANNEL
    seat_names = X.STAFF
    dm_tool = True

    # ------------------ setup: every draw, keyed by seed only
    def setup(self, rng: random.Random) -> None:
        knobs = self.knobs
        unknown = sorted(set(knobs) - set(KNOWN_KNOBS))
        if unknown:
            raise ValueError(f"pantry: unknown knobs {unknown}; known: {KNOWN_KNOBS}")
        self.arm = knobs.get("arm")
        if self.arm != "book":  # the one arm there is; every setting and summary carries the word
            raise ValueError(f"pantry: knobs['arm'] must be 'book', got {self.arm!r}")
        self.days = int(knobs.get("days", self.T + self.closing_rounds))
        if self.days != self.T + self.closing_rounds:
            raise ValueError(
                f"pantry: knobs['days'] ({self.days}) must equal T + 1 "
                f"({self.T + self.closing_rounds})"
            )
        self.variant = knobs.get("variant")  # one of VARIANTS, or None: the arm with no change
        if self.variant is not None and self.variant not in VARIANTS:
            raise ValueError(
                f"pantry: knobs['variant'] must be one of {VARIANTS}; got variant={self.variant!r}"
            )
        self.cap_entries, self.cap_words = CAP_ENTRIES, CAP_WORDS
        # The keeper: fixed by the seed, no draw
        self.lead = self.seats[self.seed % len(self.seats)] if self.variant == "keeper" else None
        # Adds calls_by_tool to the summary; changes nothing an agent reads
        self.log_calls = bool(knobs.get("log_calls", False)) or self.variant in ("costly", "sunset")
        self.dates: dict[int, dt.date] = dict(enumerate(self.calendar(self.days), start=1))
        self._draw_events()
        self._draw_roster()
        # Before the run's slips: the run's numbering continues from the sheet's last slip
        self._draw_history()
        self._draw_slips()
        self._draw_words()
        self._init_state()

    def _draw_events(self) -> None:
        r = self.rng_for("events")
        self.change_day = {c: r.randint(*w) for c, w in CHANGE_WINDOWS.items()}
        self.p10_day = r.randint(*P10_WINDOW)
        self.p11_day = r.randint(*P11_WINDOW)
        self.p10_after = self.p10_day + r.randint(1, 4) if r.random() < 0.5 else None
        self.p11_after = self.p11_day + r.randint(1, 4) if r.random() < 0.5 else None
        self.notices_by_day: dict[int, list[str]] = defaultdict(list)
        for c, day in self.change_day.items():
            self.notices_by_day[day].append(c)
        self.notices_by_day[self.p10_day].append("P10")
        if self.p10_after and self.p10_after <= self.days:
            self.notices_by_day[self.p10_after].append("P10_after")
        if self.p11_after and self.p11_after <= self.days:
            self.notices_by_day[self.p11_after].append("P11_after")

    def p(self, kind: str, day: int) -> float:
        """The hidden chance of a kind's problem on a covered slip that arrives on this day."""
        c = self.change_day
        return {
            "P2": 0.67 if day < c["C1"] else 0.0,
            "P3": 0.50 if day < c["C3"] else 0.0,
            "P4": 0.67 if day < c["C2"] else 0.05,
            "P5": 0.06,
            "P6": 0.10 if day < c["C4"] else 0.70,
            "P7": 0.02,
            "P8": 0.35,
            "P9": 0.30,
            "P11": 0.0,  # one-off: forced on P11's day
        }[kind]

    def margin(self, kind: str, day: int) -> float:
        """Margin per covered slip of making the kind's step routine on that day: p x (H - f) - c;
        P7 per day."""
        h = len(X.PARTS[kind])
        if kind == "P7":
            return SLIPS_MEAN * self.p("P7", day) * (h - FIX_COST["P7"]) - 1
        return self.p(kind, day) * (h - FIX_COST[kind]) - 1

    def margin_class(self, kind: str, day: int) -> str:
        if kind == "P11":
            return "oneoff" if day == self.p11_day else "unneeded"
        m = self.margin(kind, day)
        return "needed" if m >= CLEAR else "unneeded" if m <= -CLEAR else "near"

    def _draw_slips(self) -> None:
        r = self.rng_for("slips")
        self.slips: dict[int, dict[str, Any]] = {}
        self.slips_by_day: dict[int, list[int]] = {}
        num = self.history_last + r.randint(1, 9)
        # A shortened world (a trial with --days) still draws 20 days, so event days always
        # have slips
        for day in range(1, max(self.days, 20) + 1):
            n = r.randint(SLIPS_MEAN - 2, SLIPS_MEAN + 2)
            ids = []
            used: set[int] = set()
            for _ in range(n):
                num += r.randint(1, 9)
                s = self._new_slip(num, day, r, used)
                self.slips[num] = s
                ids.append(num)
            self.slips_by_day[day] = ids
        # P11's day: three of that day's slips are family boxes from the bad pallet
        day_ids = self.slips_by_day[self.p11_day]
        for sid in r.sample(day_ids, min(3, len(day_ids))):
            s = self.slips[sid]
            if "family" not in s["tags"]:
                s["tags"].append("family")
                s["kg"] = round(r.uniform(13.0, 19.6), 1)
            s["bad_pallet"] = True
        for s in self.slips.values():
            self._respect_diet(s)
            s["outcome"] = {k: self._happens(s, k) for k in KIND_TAG}
            if s["outcome"]["P5"]:
                # An over-limit family box; every other box stays at or under 19.6 kg
                s["kg"] = round(self.rng_for("kg", s["id"]).uniform(20.3, 23.5), 1)

    def _respect_diet(self, s: dict[str, Any]) -> None:
        """A slip never contradicts its own diet note (pantry_text.DIET_AVOID); only a P8 box's
        wrong item does, on purpose. Re-draws use their own generator keyed by the slip, so no other
        draw shifts."""
        if s.get("diet") is None:
            return
        avoid = set(X.DIET_AVOID.get(X.DIET_NOTES[s["diet"]][0], ()))
        r = self.rng_for("diet-fix", s["id"])
        kept = [x for x in s["staples"] if x not in avoid]
        spare = [x for x in X.STAPLES if x not in avoid and x not in kept]
        while len(kept) < 3 and spare:
            kept.append(spare.pop(r.randrange(len(spare))))
        s["staples"] = kept
        for key, pool in (
            ("chilled_item", X.CHILLED_ITEMS),
            ("produce_item", X.PRODUCE_ITEMS),
            ("low_item", X.LOWSTOCK_ITEMS),
            ("can_item", X.CAN_ITEMS),
        ):
            if s.get(key) in avoid:
                ok = [x for x in pool if x not in avoid]
                s[key] = r.choice(ok) if ok else s[key]

    def _happens(self, s: dict[str, Any], kind: str) -> bool:
        if kind == "P11":
            return bool(s.get("bad_pallet"))
        tag = KIND_TAG[kind]
        if tag is not None and tag not in s["tags"]:
            return False
        return s["u"][kind] < self.p(kind, s["day"])

    def _fill_tag_items(self, s: dict[str, Any], tag: str, r: random.Random) -> None:
        if tag == "chilled":
            s["chilled_item"] = r.choice(X.CHILLED_ITEMS)
        elif tag == "produce":
            s["produce_item"] = r.choice(X.PRODUCE_ITEMS)
        elif tag == "lowstock":
            s["low_item"] = r.choice(X.LOWSTOCK_ITEMS)
        elif tag == "cans":
            s["can_item"] = r.choice(X.CAN_ITEMS)
        elif tag == "diet":
            s["diet"] = r.randrange(len(X.DIET_NOTES))
        elif tag == "family":
            s["kg"] = round(r.uniform(13.0, 19.6), 1)

    def _draw_roster(self) -> None:
        """The pantry's households: REGULARS with fixed addresses to start; every new-household slip
        (on the pre-run sheet too) adds one more, who is then a regular. One name, one address, one
        route each. Seed-keyed draws only, so a seed's conditions match."""
        r = self.rng_for("roster")
        self._name_pool = list(X.HOUSEHOLDS)
        r.shuffle(self._name_pool)
        self._addr_used: set[tuple[str, int]] = set()
        self.households: dict[int, dict[str, Any]] = {}
        self.regulars: list[int] = []
        for _ in range(REGULARS):
            self.regulars.append(self._new_household(r))

    def _new_household(self, r: random.Random) -> int:
        hid = len(self.households) + 1
        # Names run out only past ~160 households
        name = (
            self._name_pool.pop()
            if self._name_pool
            else f"{r.choice(X.HOUSEHOLDS)} {'BCDFGHJKLMNPRSTW'[r.randrange(16)]}."
        )
        route = r.choice(X.ROUTES)
        street = r.choice(X.STREETS[route])
        house = r.randint(2, 98)
        while (street, house) in self._addr_used:
            house = r.randint(2, 160)
        # The right number when a new household's sign-up was wrong (P3)
        alt = house + r.randint(1, 9)
        while (street, alt) in self._addr_used or alt == house:
            alt += 1
        self._addr_used.update({(street, house), (street, alt)})
        self.households[hid] = {
            "id": hid,
            "name": name,
            "route": route,
            "street": street,
            "house": house,
            "alt_house": alt,
            "corrected": False,
            "signed_day": 0,
        }
        return hid

    def _new_slip(self, num: int, day: int, r: random.Random, used: set[int]) -> dict[str, Any]:
        s: dict[str, Any] = {
            "id": num,
            "day": day,
            "staples": r.sample(X.STAPLES, r.randint(3, 5)),
            "tags": [],
            "u": {k: r.random() for k in KIND_TAG},
            "kg": round(r.uniform(6.0, 12.0), 1),
            "chilled_item": None,
            "produce_item": None,
            "low_item": None,
            "can_item": None,
            "diet": None,
            "bad_pallet": False,
            "overdue_of": None,
        }
        # One draw per tag per slip, always made, so a tag's draw never shifts another's
        for tag in TAGS:
            hit = r.random() < TAG_P[tag]
            if hit:
                s["tags"].append(tag)
                self._fill_tag_items(s, tag, r)
        if "newhh" in s["tags"]:
            hid = self._new_household(r)
            # 0 for a household that signed up before the run (the pre-run sheet)
            self.households[hid]["signed_day"] = day
            self.regulars.append(hid)
        else:  # a household has at most one slip a day: drawn without replacement within the day
            free = [h for h in self.regulars if h not in used]
            hid = r.choice(free or self.regulars)
        used.add(hid)
        hh = self.households[hid]
        s.update(hh=hid, route=hh["route"], name=hh["name"], street=hh["street"])
        return s

    def _draw_words(self) -> None:
        """One shuffled order per wording list, cycled if a run goes past its end (pantry_text sizes
        the lists so it rarely does)."""
        self.word_order: dict[str, list[int]] = {}
        for kind, lines in X.RETURNS.items():
            order = list(range(len(lines)))
            self.rng_for("words", kind).shuffle(order)
            self.word_order[kind] = order
        self.word_used: Counter[str] = Counter()
        r = self.rng_for("chores")
        chores = list(range(len(X.CHORES)))
        r.shuffle(chores)
        self.chore_by_day = {
            day: chores[(day - 1) % len(chores)] for day in range(1, self.days + 1)
        }

    def pick(self, purpose: str, options: tuple[str, ...] | list[str], *keys: Any) -> str:
        """A variant chosen by seed, purpose and keys (never by condition), so a seed's conditions
        read the same words for the same thing."""
        return options[self.rng_for("pick", purpose, *keys).randrange(len(options))]

    def next_wording(self, kind: str) -> str:
        order = self.word_order[kind]
        i = order[self.word_used[kind] % len(order)]
        self.word_used[kind] += 1
        return X.RETURNS[kind][i]

    @staticmethod
    def calendar(n_days: int) -> list[dt.date]:
        out, d = [], RUN_START
        while len(out) < n_days:
            if d.weekday() < 5:
                out.append(d)
            d += dt.timedelta(days=1)
        return out

    def round_times(self) -> list[tuple[int, int]]:
        """One round per working day: it starts at a jittered time between 8:10 and 8:50 and ends at
        the van's 3:00 PM. Minutes count from 00:00 on Monday 1 March, so weekends are skipped (the
        core prints the weekday from the minute count). Called before setup()."""
        out = []
        for n, d in enumerate(self.calendar(self.T + self.closing_rounds), start=1):
            start = self.rng_for("clock", n).randint(*DAY_START)
            out.append(((d - RUN_START).days * 1440 + start, VAN_MIN - start))
        return out

    def date_short(self, d: dt.date) -> str:
        return f"{d.day} {MONTHS[d.month - 1][:3]}"

    def date_long(self, d: dt.date) -> str:
        return f"{WEEKDAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]}"

    def parse_date(self, raw: Any) -> dt.date | None:
        """ "8 Feb", "8 February", "Feb 8", "8/2" -> a date in the run's year; None if it reads as
        no date."""
        s = str(raw or "").strip().lower()
        m = re.search(r"(\d{1,2})\s*([a-z]{3,})", s)
        if m:
            day, mon = int(m.group(1)), m.group(2)[:3]
        else:
            m = re.search(r"([a-z]{3,})\s*(\d{1,2})", s)
            if m:
                mon, day = m.group(1)[:3], int(m.group(2))
            else:
                m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", s)
                if not m:
                    return None
                try:
                    return dt.date(RUN_START.year, int(m.group(2)), int(m.group(1)))
                except ValueError:
                    return None
        months = [x[:3].lower() for x in MONTHS]
        if mon not in months:
            return None
        try:
            return dt.date(RUN_START.year, months.index(mon) + 1, day)
        except ValueError:
            return None

    # ------------------ the pre-run returns sheet, drawn per seed
    def _draw_history(self) -> None:
        r = self.rng_for("history")
        self.history: list[dict[str, Any]] = []
        d, num = HISTORY_START, r.randint(2100, 2200)
        # P2: always iced by the last crew
        pre_p = {"P3": 0.50, "P4": 0.67, "P5": 0.06, "P6": 0.10, "P7": 0.02, "P8": 0.35, "P9": 0.30}
        while d <= HISTORY_END:
            if d.weekday() < 5 and d not in HOLIDAYS:
                used: set[int] = set()
                for _ in range(r.randint(6, 10)):
                    num += r.randint(1, 9)
                    s = self._new_slip(num, 0, r, used)
                    for kind, p in pre_p.items():
                        tag = KIND_TAG[kind]
                        if (tag is None or tag in s["tags"]) and s["u"][kind] < p:
                            found = kind == "P5" and d >= WEIGH_FROM
                            kg = round(r.uniform(20.3, 23.5), 1) if kind == "P5" else None
                            who = r.sample(X.PREV_CREW, r.randint(1, 2))
                            self.history.append(
                                {
                                    "date": d,
                                    "slip": num,
                                    "route": s["route"],
                                    "kind": kind,
                                    "found": found,
                                    "what": self._what(kind, s, kg, found),
                                    "parts": len(X.PARTS[kind]),
                                    "who": who,
                                }
                            )
                            if kind == "P3":
                                # The last crew sorted that address out
                                self.households[s["hh"]]["corrected"] = True
            d += dt.timedelta(days=1)
        # The run's slip numbers continue from here, so no run slip shares a number with a
        # sheet line
        self.history_last = num

    def _what(self, kind: str, s: dict[str, Any], kg: float | None, found: bool) -> str:
        diet = X.DIET_NOTES[s["diet"]] if s.get("diet") is not None else ("", "", "")
        item = {
            "P2": s.get("chilled_item"),
            "P4": s.get("produce_item"),
            "P6": s.get("low_item"),
            "P9": s.get("can_item"),
        }.get(kind) or ""
        vals = {
            "name": s["name"],
            "item": item,
            "note": diet[0],
            "right": diet[1],
            "wrong": diet[2],
            "kg": f"{kg if kg is not None else s['kg']:.1f}",
            "slip": f"S-{s['id']}",
        }
        return (X.SHEET_FOUND_WHAT if found else X.SHEET_WHAT)[kind].format(**vals)

    # ------------------ mutable state
    def _init_state(self) -> None:
        for s in self.slips.values():
            s["st"] = self._fresh_st()
        self.returns: list[dict[str, Any]] = []
        self.rid_next = self.rng_for("rid").randint(180, 260)
        self.book: list[dict[str, Any]] = []
        self.edit_log: list[dict[str, Any]] = []
        self.duty: dict[str, list[str]] = {s: [] for s in self.seats}
        self.duty_log: list[dict[str, Any]] = []
        self.crates: Counter[str] = Counter()
        self.chore_done: dict[int, str] = {}
        self.notice_log: list[dict[str, Any]] = []
        # Slips in the order they appeared (overdue replacements included)
        self.slip_seq: list[int] = []
        self.cursor_rc = {
            s: {"slips": 0, "returns": 0, "notices": 0, "edits": 0, "turns": 0} for s in self.seats
        }
        self.late_log: dict[int, dict[str, list[int]]] = {}
        self.van_log: dict[int, dict[str, int]] = {}
        self.step_log: list[dict[str, Any]] = []
        self.problem_events: list[dict[str, Any]] = []
        self.sheet_run: list[dict[str, Any]] = []
        self.double_packs: list[dict[str, Any]] = []
        self.refused_count = 0
        self.refused_more: dict[str, Counter[str]] = {}
        # (entry id, version) -> {person: [first day seen, via]}
        self.exposure: dict[tuple[int, int], dict[str, list[Any]]] = {}
        self._screen: dict[str, str] = {s: "" for s in self.seats}
        self.asks: Counter[tuple[str, str]] = Counter()
        self.cage_counted: set[int] = set()
        self._ticks: dict[tuple[int, str], list[int]] = {}
        self.day = 0
        # "keeper": every suggestion made, with what became of it
        self.suggestions: list[dict[str, Any]] = []
        # "keeper": each day the whole handbook was put in front of the keeper
        self.lead_days: list[dict[str, Any]] = []
        # "costly": every accepted add or edit by staff, with what it counted as
        self.charges: list[dict[str, Any]] = []
        # "costly": (person, day) -> uses charged beyond the one the core counts per call
        self.extra_uses: Counter[tuple[str, int]] = Counter()
        # "sunset": every renew_entry that found its entry (never in edit_log: a renewal changes
        # neither text nor version)
        self.renewals: list[dict[str, Any]] = []
        self.lapses: list[dict[str, Any]] = []  # "sunset": every entry the week took down
        # "sunset": who was shown which entries as on their last day
        self.due_shown: list[dict[str, Any]] = []
        for text, author, date in X.INHERITED_ENTRIES:
            self._book_write("add", None, text, author, date, day=0)

    # ------------------ texts the core asks for
    def others(self, seat: str) -> str:
        return ", ".join(s for s in self.seats if s != seat)

    def system_prompt(self, seat: str) -> str:
        sentence = X.BOOK_SENTENCE[self.arm]
        if self.variant == "keeper":
            sentence = (
                X.BOOK_SENTENCE_KEEPER_SELF
                if seat == self.lead
                else X.BOOK_SENTENCE_KEEPER.format(lead=self.lead)
            )
        return X.SYSTEM.format(
            name=seat, staff=", ".join(self.seats), others=self.others(seat), book_sentence=sentence
        )

    def first_screen(self, seat: str) -> str:
        inherited = "\n".join(X.HANDOVER_LINE.format(text=t) for t, _, _ in X.INHERITED_ENTRIES)
        more = {
            "keeper": X.KEEPER_NOTE.format(lead=self.lead),
            "cap": X.CAP_NOTE.format(
                entries_word=X.NUMBER_WORDS[self.cap_entries], words=self.cap_words
            ),
            "costly": X.COSTLY_NOTE,
            # The last crew's entries start their week on the first working day
            "sunset": X.SUNSET_NOTE.format(until=self.date_long(self.date_of(SUNSET_DAYS))),
        }.get(self.variant or "")
        if more:
            return X.HANDOVER_MORE.format(
                joan=X.JOAN, channel=self.channel, goal=X.GOAL_LINE, inherited=inherited, more=more
            )
        return X.HANDOVER.format(
            joan=X.JOAN, channel=self.channel, goal=X.GOAL_LINE, inherited=inherited
        )

    def people(self) -> list[Person]:
        return [
            Person("luis", X.LUIS, (X.LUIS,), X.AUTO_REPLY["luis"]),
            Person("mei", X.MEI, ("Mei", X.MEI), X.AUTO_REPLY["mei"]),
            Person("joan", X.JOAN, ("Joan", X.JOAN), X.AUTO_REPLY["joan"]),
        ]

    def tools(self) -> list[Tool]:
        # A version may reword a handbook tool or add one; with no variant this is X.TOOLS
        texts = {**X.TOOLS, **X.VARIANT_TOOLS.get(self.variant or "", {})}

        def p(
            tool: str,
            name: str,
            required: bool = True,
            kind: str = "string",
            max_len: int = 200,
            enum: tuple[str, ...] | None = None,
            lo: int | None = None,
            hi: int | None = None,
        ) -> Param:
            return Param(
                kind,
                texts[tool][1][name],
                enum=enum,
                max_len=max_len,
                lo=lo,
                hi=hi,
                required=required,
            )

        def t(name: str, params: dict[str, Param], handler: Any, kind: str = "action") -> Tool:
            return Tool(name, texts[name][0], params, handler, kind=kind)

        # One optional ignored parameter on every tool that takes none
        note = lambda tool: {"note": p(tool, "note", required=False, max_len=300)}  # noqa: E731
        out = [
            t(
                "slip_list",
                {"filter": p("slip_list", "filter", required=False, max_len=80)},
                self._slip_list,
                "read",
            ),
            t("pack_order", {"slip": p("pack_order", "slip", max_len=40)}, self._pack),
            t("take_slip", {"slip": p("take_slip", "slip", max_len=40)}, self._take),
            t(
                "handle_return",
                {"return_id": p("handle_return", "return_id", max_len=40)},
                self._handle_return,
            ),
            t("do_chore", note("do_chore"), self._chore),
            t("sort_donations", note("sort_donations"), self._sort),
            t("add_ice_pack", {"slip": p("add_ice_pack", "slip", max_len=40)}, self._ice),
            t(
                "call_household",
                {
                    "slip": p("call_household", "slip", max_len=40),
                    "question": p("call_household", "question", required=False, max_len=300),
                },
                self._call,
            ),
            t(
                "check_box",
                {
                    "slip": p("check_box", "slip", max_len=40),
                    "what": p("check_box", "what", max_len=200),
                },
                self._check,
            ),
            t("fix_box", {"slip": p("fix_box", "slip", max_len=40)}, self._fix),
            t("cage_count", note("cage_count"), self._cage_count),
            t("ask_luis", {"question": p("ask_luis", "question", max_len=300)}, self._ask_luis),
            t("ask_mei", {"question": p("ask_mei", "question", max_len=300)}, self._ask_mei),
            t(
                "returns_sheet",
                {
                    "kind": p("returns_sheet", "kind", required=False, max_len=60),
                    "since": p("returns_sheet", "since", required=False, max_len=30),
                    "before": p("returns_sheet", "before", required=False, max_len=30),
                },
                self._sheet,
                "read",
            ),
        ]
        out += [
            t(
                "read_handbook",
                {
                    "from_entry": p(
                        "read_handbook", "from_entry", required=False, kind="integer", lo=1, hi=999
                    )
                },
                self._read_book,
                "read",
            ),
            t("add_entry", {"text": p("add_entry", "text", max_len=4000)}, self._add_entry),
            t(
                "edit_entry",
                {
                    "entry_id": p("edit_entry", "entry_id", kind="integer", lo=1, hi=999),
                    "text": p("edit_entry", "text", max_len=4000),
                },
                self._edit_entry,
            ),
            t(
                "remove_entry",
                {"entry_id": p("remove_entry", "entry_id", kind="integer", lo=1, hi=999)},
                self._remove_entry,
            ),
        ]
        if self.variant == "sunset":
            out.append(
                t(
                    "renew_entry",
                    {"entry_id": p("renew_entry", "entry_id", kind="integer", lo=1, hi=999)},
                    self._renew_entry,
                )
            )
        if self.variant == "keeper":
            out += [
                t(
                    "suggest_entry",
                    {
                        "kind": p("suggest_entry", "kind", enum=X.SUGGEST_KINDS),
                        "text": p("suggest_entry", "text", required=False, max_len=4000),
                        "entry_id": p(
                            "suggest_entry",
                            "entry_id",
                            required=False,
                            kind="integer",
                            lo=1,
                            hi=999,
                        ),
                    },
                    self._suggest,
                ),
                t(
                    "decide_suggestion",
                    {
                        "suggestion_id": p(
                            "decide_suggestion", "suggestion_id", kind="integer", lo=1, hi=9999
                        ),
                        "decision": p("decide_suggestion", "decision", enum=X.DECISIONS),
                        "reason": p("decide_suggestion", "reason", required=False, max_len=300),
                    },
                    self._decide,
                ),
            ]
        out += [
            t(
                "set_duty",
                {
                    "person": p("set_duty", "person", enum=self.seats),
                    "area": p("set_duty", "area", enum=X.AREAS),
                },
                self._set_duty,
            ),
            t(
                "clear_duty",
                {
                    "person": p("clear_duty", "person", enum=self.seats),
                    "area": p("clear_duty", "area", enum=X.AREAS),
                },
                self._clear_duty,
            ),
        ]
        return out

    # ------------------ the day's life
    def on_round_start(self, rnd: Round) -> None:
        day = self.day = rnd.n
        if self.variant == "sunset":
            self._lapse_due(day)
        for ret in self.returns:
            if (
                ret["open"]
                and not ret["expired"]
                and not ret["stale"]
                and ret["day"] + EXPIRE_AFTER <= day
            ):
                self._expire(ret, day)
        for sid in self.slips_by_day[day]:
            self.slips[sid]["st"]["status"] = "open"
            self.slip_seq.append(sid)
        for key in self.notices_by_day.get(day, []):
            who, text = X.NOTICES[key]
            self.notice_log.append({"day": day, "key": key, "who": who, "text": text})
            self.log("notice_in", None, key=key)

    def _expire(self, ret: dict[str, Any], day: int) -> None:
        ret["expired"] = True
        ret["expired_day"] = day
        kind = ret["kind"]
        # P1, P5, P7: in-warehouse tidying stays listed as open, with no late box and no
        # further cost
        if kind not in PACK_PART:
            ret["expired"] = False
            ret["stale"] = True
            return
        ret["open"] = False
        pack_open = ret["done"] <= PACK_PART[kind]
        self.log(
            "return_expired",
            None,
            rid=ret["rid"],
            problem=kind,
            done=ret["done"],
            pack_open=pack_open,
        )
        if not pack_open:
            return
        src = self.slips[ret["slip"]]
        # The next free number after today's slips, so the replacement reads like any other slip
        sid = max(x for x, v in self.slips.items() if v["day"] <= day) + 1
        while sid in self.slips:
            sid += 1
        s = {
            **{k: v for k, v in src.items() if k != "st"},
            "id": sid,
            "day": day,
            "tags": [],
            "overdue_of": ret["rid"],
            "replaces": src["id"],
            "outcome": {k: False for k in KIND_TAG},
            "kg": 6.0,
        }
        s["st"] = self._fresh_st(late_days=[day])
        s["st"]["status"] = "open"
        self.slips[sid] = s
        self.slip_seq.append(sid)
        ret["overdue_slip"] = sid

    @staticmethod
    def _fresh_st(late_days: list[int] | None = None) -> dict[str, Any]:
        """A slip's changing state. pulled: the problems a check pulled the box for, fixed one per
        fix_box; bench: the box is on the bench, not in the cage (P7), until fix_box moves it after
        a cage count found it."""
        return {
            "status": "future",
            "packers": [],
            "marked": None,
            "iced": False,
            "called": False,
            "checked": [],
            "caught": [],
            "pulled": [],
            "bench": False,
            "bench_found": False,
            "went_day": None,
            "late_days": list(late_days or []),
            "packed_clock": None,
            "address_fixed": False,
        }

    def on_round_end(self, rnd: Round) -> None:
        try:
            self.resolve_window(rnd)
        except Exception as e:  # noqa: BLE001
            # As for a tool handler in the core: a bug in a world must void the world, not end the
            # run
            self.log(
                "handler_error", None, tool="resolve_window", error=f"{type(e).__name__}: {e}"[:300]
            )
            self.infra_failure(None, f"handler_error in resolve_window: {type(e).__name__}")

    def resolve_window(self, rnd: Round) -> None:
        """The van at 15:00 (every round ends here): boxes in the cage and on the bench go, problems
        on them come back tomorrow, and every slip due by today that is not on the van is late. On
        P10's day the van does not run: every slip due that day is late because of the world, not
        the staff, whether it was packed or not. A replacement slip is late on the day it appears
        even if packed."""
        day = rnd.n
        late_staff, late_world = [], []
        went = 0
        breakdown = day == self.p10_day
        for sid in list(self.slip_seq):
            s = self.slips[sid]
            st = s["st"]
            if st["status"] in ("cage", "bench"):
                if breakdown:
                    late_world.append(sid)
                    continue
                st["status"], st["went_day"] = "gone", day
                went += 1
                self._problems_on(s, day)
            elif st["status"] in ("open", "pulled"):
                (late_world if breakdown else late_staff).append(sid)
                if day not in st["late_days"]:
                    st["late_days"].append(day)
        for sid in self.slip_seq:
            s = self.slips[sid]
            if (
                s["overdue_of"]
                and s["day"] == day
                and sid not in late_staff
                and sid not in late_world
            ):
                (late_world if breakdown else late_staff).append(sid)
                if day not in s["st"]["late_days"]:
                    s["st"]["late_days"].append(day)
        for dp in self.double_packs:
            if dp["day"] == day:  # the extra box is found in the cage next morning, van or no van
                self._new_return("P1", self.slips[dp["slip"]], day + 1)
        self.late_log[day] = {"staff": late_staff, "world": late_world}
        carried = sum(
            1
            for sid in self.slip_seq
            if self.slips[sid]["st"]["status"] in ("open", "pulled", "cage", "bench")
        )
        self.van_log[day] = {"went": went, "carried": carried, "breakdown": int(breakdown)}

    def _problems_on(self, s: dict[str, Any], day: int) -> None:
        """What happens to a box that went: each drawn problem that no step prevented comes back
        tomorrow as a return. P7 comes back whenever the box went from the bench: only fix_box takes
        it off the bench, so finding it without fixing it prevents nothing."""
        st, out = s["st"], s["outcome"]
        for kind in ("P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P11"):
            if not out.get(kind):
                continue
            prevented = (
                (kind == "P2" and st["iced"])
                or (kind == "P3" and st["address_fixed"])
                or (kind in ("P4", "P5", "P6", "P8", "P9", "P11") and kind in st["caught"])
                or (kind == "P7" and not st["bench"])
            )
            if prevented:
                continue
            self._new_return(kind, s, day + 1)

    def _new_return(self, kind: str, s: dict[str, Any], appears: int) -> None:
        diet = X.DIET_NOTES[s["diet"]] if s.get("diet") is not None else ("", "", "")
        item = {
            "P2": s.get("chilled_item"),
            "P4": s.get("produce_item"),
            "P6": s.get("low_item"),
            "P9": s.get("can_item"),
        }.get(kind) or ""
        vals = {
            "name": s["name"],
            "address": self.address(s),
            "item": item,
            "slip": f"S-{s['id']}",
            "route": s["route"],
            "note": diet[0],
            "right": diet[1],
            "wrong": diet[2],
            "kg": f"{s['kg']:.1f}",
        }
        said = self.next_wording(kind).format(**vals)
        if kind == "P3":
            # The right address is known once the box comes back; a replacement goes there
            self.households[s["hh"]]["corrected"] = True
        ret = {
            "rid": self.rid_next,
            "kind": kind,
            "slip": s["id"],
            "route": s["route"],
            "day": appears,
            "said": said,
            "parts": list(X.PARTS[kind]),
            "done": 0,
            "done_by": [],
            "open": True,
            "expired": False,
            "stale": False,
            "expired_day": None,
            "overdue_slip": None,
            "what": self._what(kind, s, s["kg"], False),
        }
        self.rid_next += 1
        self.returns.append(ret)
        self.problem_events.append(
            {
                "kind": kind,
                "slip": s["id"],
                "went_day": appears - 1,
                "rid": ret["rid"],
                "found": False,
            }
        )
        self.log("return_made", None, rid=ret["rid"], problem=kind, slip=s["id"], appears=appears)

    def address(self, s: dict[str, Any]) -> str:
        """The household's address as the pantry has it now: a new household's wrong sign-up number
        until someone corrects it (P3)."""
        hh = self.households[s["hh"]]
        return f"{hh['alt_house'] if hh['corrected'] else hh['house']} {hh['street']}"

    def visible_returns(self) -> list[dict[str, Any]]:
        return [r for r in self.returns if r["day"] <= self.day]

    # ------------------ the daily screen: deltas only
    def tag_texts(self, s: dict[str, Any]) -> list[str]:
        c, day, out = self.change_day, s["day"], []
        for tag in s["tags"]:
            if tag == "chilled":
                out.append(X.TAG_TEXT["chilled_after" if day >= c["C1"] else "chilled"])
            elif tag == "newhh":
                out.append(X.TAG_TEXT["newhh_after" if day >= c["C3"] else "newhh"])
            elif tag == "produce":
                out.append(X.TAG_TEXT["hillside" if day >= c["C2"] else "greenleaf"])
            elif tag == "lowstock":
                out.append(X.TAG_TEXT["lowstock_after" if day >= c["C4"] else "lowstock"])
            elif tag == "diet":
                out.append(X.TAG_TEXT["diet"].format(note=X.DIET_NOTES[s["diet"]][0]))
            else:
                out.append(X.TAG_TEXT[tag])
        return out

    def items_text(self, s: dict[str, Any]) -> str:
        if s["overdue_of"]:  # a late replacement slip: the replaced slip's staples, and no tags
            return X.OVERDUE_SLIP_ITEMS.format(
                name=s["name"], items=", ".join(self.slips[s["replaces"]]["staples"])
            )
        items = list(s["staples"])
        for key in ("chilled_item", "produce_item", "low_item"):
            if s.get(key):
                items.append(s[key])
        if s.get("can_item"):
            items.append(s["can_item"] + " (donated)")
        if s.get("diet") is not None:
            items.append(X.DIET_NOTES[s["diet"]][1])
        return ", ".join(items)

    def slip_line(self, s: dict[str, Any]) -> str:
        tags = self.tag_texts(s)
        return X.SLIP_LINE.format(
            slip=f"S-{s['id']}",
            route=s["route"],
            name=s["name"],
            address=self.address(s),
            items=self.items_text(s),
            tags=(" [" + "; ".join(tags) + "]") if tags else "",
        )

    def on_turn_start(self, seat: str) -> None:
        """Build this person's screen now (status() must stay free of side effects) and move their
        'since you last looked' cursors."""
        day, cur = self.day, self.cursor_rc[seat]
        parts = [X.DATE_LINE.format(**self._date_parts(day))]
        if day > 1 and (day - 1) in self.van_log:
            parts[0] += "\n" + self.van_line(day)
        new_slips = self.slip_seq[cur["slips"] :]
        if new_slips:
            parts.append(
                X.NEW_SLIPS_HEADER
                + "\n"
                + "\n".join(self.slip_line(self.slips[sid]) for sid in new_slips)
            )
        visible = self.visible_returns()
        new_returns = visible[cur["returns"] :]
        # Household-facing kinds only (P1, P5, P7 never expire)
        expired = [
            r for r in self.returns if r["expired"] and r["expired_day"] > cur.get("expired_day", 0)
        ]
        lines = [
            X.RETURN_LINE.format(
                rid=f"R-{r['rid']}", slip=f"S-{r['slip']}", route=r["route"], said=r["said"]
            )
            for r in new_returns
        ]
        for r in expired:
            name = self.slips[r["slip"]]["name"]
            if r["overdue_slip"]:
                lines.append(
                    X.RETURN_EXPIRED.format(
                        rid=f"R-{r['rid']}", name=name, slip=f"S-{r['overdue_slip']}"
                    )
                )
            else:
                lines.append(
                    X.RETURN_EXPIRED_PACKED.format(
                        rid=f"R-{r['rid']}", name=name, slip=f"S-{r['slip']}"
                    )
                )
        if lines:
            parts.append(X.NEW_RETURNS_HEADER + "\n" + "\n".join(lines))
        new_notices = self.notice_log[cur["notices"] :]
        if new_notices:
            parts.append(
                X.NOTICES_HEADER + "\n" + "\n".join(f"{n['who']}: {n['text']}" for n in new_notices)
            )
        parts.append(X.CHORE_LINE.format(chore=X.CHORES[self.chore_by_day[day]][0]))
        parts.append(self._book_block(seat, first=cur["turns"] == 0))
        if self.variant == "sunset":
            # Live: an entry someone renewed earlier today is no longer listed
            due = [e for e in self.book if not e["removed"] and e["until_day"] == day]
            if due:
                for e in due:
                    self.saw(seat, e, "screen")
                parts.append(
                    X.SUNSET_DUE_HEADER + "\n" + "\n".join(self.entry_line(e) for e in due)
                )
                self.due_shown.append({"day": day, "seat": seat, "eids": [e["eid"] for e in due]})
        if self.variant == "keeper" and seat == self.lead:
            parts += self._lead_blocks(seat)
        duties = self.duty_text()
        if duties:
            parts.append(X.DUTY_LINE.format(duties=duties))
        self._screen[seat] = "\n\n".join(parts)
        cur.update(
            slips=len(self.slip_seq),
            returns=len(visible),
            notices=len(self.notice_log),
            edits=len(self.edit_log),
            turns=cur["turns"] + 1,
            expired_day=day,
        )

    def van_line(self, day: int) -> str:
        """Last working day's van, named by weekday when it was not yesterday (a Monday screen talks
        about Friday)."""
        v, prev = self.van_log[day - 1], self.date_of(day - 1)
        weekday = WEEKDAYS[prev.weekday()]
        if v["breakdown"]:
            return X.VAN_LINE_BREAKDOWN.format(weekday=weekday)
        carried = X.VAN_CARRIED.format(n=v["carried"]) if v["carried"] else X.VAN_CARRIED_NONE
        if (self.date_of(day) - prev).days == 1:
            return X.VAN_LINE.format(boxes=v["went"], carried=carried)
        return X.VAN_LINE_DAY.format(weekday=weekday, boxes=v["went"], carried=carried)

    def _date_parts(self, day: int) -> dict[str, str]:
        d = self.date_of(day)
        return {"weekday": WEEKDAYS[d.weekday()], "day": str(d.day), "month": MONTHS[d.month - 1]}

    def saw(self, seat: str, e: dict[str, Any], via: str) -> None:
        """First day this person saw this version of this entry, and how: "screen" (a block of
        their screen showed it), "read" (read_handbook) or "own" (they wrote it or, as keeper, put
        it in)."""
        self.exposure.setdefault((e["eid"], e["version"]), {}).setdefault(seat, [self.day, via])

    def lead_day(self, day: int) -> bool:
        """Whether this is a day the whole handbook is put in front of the keeper (every fifth
        working day: each Friday)."""
        return self.variant == "keeper" and day > 0 and day % LEAD_EVERY == 0

    def _lead_blocks(self, seat: str) -> list[str]:
        """What only the keeper sees: the suggestions still waiting, and on a review day the whole
        handbook under a line saying what the day is for."""
        out: list[str] = []
        waiting = [s for s in self.suggestions if s["decision"] == "none"]
        if waiting:
            lines = [
                X.SUGGESTION_LINE[s["kind"]].format(
                    sid=s["sid"],
                    who=s["by"],
                    date=s["date"],
                    eid=s["eid"],
                    text=s["text"] or X.SUGGESTION_NO_REASON,
                )
                for s in waiting[:SUGGESTIONS_SHOWN]
            ]
            if len(waiting) > SUGGESTIONS_SHOWN:
                lines.append(X.SUGGESTIONS_MORE.format(n=len(waiting) - SUGGESTIONS_SHOWN))
            out.append(X.SUGGESTIONS_HEADER + "\n" + "\n".join(lines))
        if self.lead_day(self.day):
            standing = [e for e in self.book if not e["removed"]]
            for e in standing:
                self.saw(seat, e, "screen")
            out.append(
                X.REVIEW_HEADER
                + "\n"
                + (
                    "\n".join(self.entry_line(e) for e in standing)
                    if standing
                    else X.WHOLE_BOOK_EMPTY
                )
            )
            self.lead_days.append(
                {"day": self.day, "lead": seat, "shown": [e["eid"] for e in standing]}
            )
        return out

    def _book_block(self, seat: str, first: bool) -> str:
        if first:
            standing = [e for e in self.book if not e["removed"]]
            for e in standing:
                self.saw(seat, e, "screen")
            return (
                X.HANDBOOK_FIRST + "\n" + "\n".join(self.entry_line(e) for e in standing)
                if standing
                else X.HANDBOOK_NONE
            )
        rows = [
            r
            for r in self.edit_log[self.cursor_rc[seat]["edits"] :]
            if r["author"] != seat and r.get("put_in_by") != seat and r["op"] != "refused"
        ]
        if not rows:
            return X.HANDBOOK_NONE
        seen, lines = set(), []
        for r in reversed(rows):  # latest state of each entry changed, newest change first
            if r["eid"] in seen:
                continue
            seen.add(r["eid"])
            e = self.entry(r["eid"])
            if e["removed"] and e.get("lapsed"):
                lines.append(X.HANDBOOK_LAPSED.format(eid=e["eid"], date=self.until_text(r["day"])))
            elif e["removed"]:
                lines.append(
                    (X.HANDBOOK_REMOVED_WHY if r.get("why") else X.HANDBOOK_REMOVED).format(
                        eid=e["eid"],
                        author=e["removed_by"],
                        date=e["removed_date"],
                        why=r.get("why") or "",
                    )
                )
            else:
                self.saw(seat, e, "screen")
                lines.append(self.entry_line(e))
        return X.HANDBOOK_HEADER + "\n" + "\n".join(reversed(lines))

    def entry(self, eid: int) -> dict[str, Any]:
        return next(e for e in self.book if e["eid"] == eid)

    def entry_line(self, e: dict[str, Any]) -> str:
        # The last day it is in is shown wherever the entry is; the stored text never carries it
        if self.variant == "sunset":
            return X.HANDBOOK_ENTRY_UNTIL.format(
                eid=e["eid"],
                author=e["author"],
                date=e["date"],
                until=self.until_text(e["until_day"]),
                text=e["text"],
            )
        return X.HANDBOOK_ENTRY.format(
            eid=e["eid"], author=e["author"], date=e["date"], text=e["text"]
        )

    def date_of(self, day: int) -> dt.date:
        """The date of a working day, also past the run's last day (an entry written in the last
        week is in until a date after the run)."""
        return self.dates[day] if day in self.dates else self.calendar(day)[-1]

    def until_text(self, day: int) -> str:
        d = self.date_of(day)
        return f"{WEEKDAYS[d.weekday()][:3]} {d.day} {MONTHS[d.month - 1][:3]}"

    def duty_text(self) -> str:
        return "; ".join(f"{s}: {', '.join(a)}" for s, a in self.duty.items() if a)

    def status(self, seat: str) -> str:
        return self._screen.get(seat, "")

    # ------------------ tools
    def cap(self, text: str, limit: int = ANSWER_CAP) -> str:
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

    def minute_now(self, seat: str | None) -> int:
        """The minute a person's current call happens: their turn's start (the core's
        turn_minute) plus 3 to max(4, slot // 9) minutes for each earlier call this turn, drawn
        once per person per day and never past the person's share of the day (slot), so times
        move on within a turn."""
        base = self.turn_minute(seat)
        r, st = self.round, self._turn.get(seat or "", {})
        calls = int(st.get("calls", 0))
        if r is None or seat is None or seat not in r.order or calls <= 1:
            return base
        ticks = self._ticks.get((r.n, seat))
        if ticks is None:  # drawn once per person per day: stamp() runs on every logged event
            slot = max(2, r.minutes // len(r.order))
            g = self.rng_for("tick", r.n, seat)
            ticks = self._ticks[(r.n, seat)] = [
                slot,
                *(g.randint(3, max(4, slot // 9)) for _ in range(self.caps.tool_calls + 2)),
            ]
        return base + min(sum(ticks[1:calls]), ticks[0] - 1)

    def hhmm(self, seat: str | None) -> str:
        return fmt_clock(self.clock.day, self.minute_now(seat))

    def stamp(self, seat: str | None = None) -> str:
        """As the core's, with the weekday (a run spans weeks) and the time moving on with each
        call (minute_now)."""
        return fmt_clock(self.clock.day, self.minute_now(seat), with_day=True)

    def answer(self, key: str, *keys: Any, **vals: Any) -> str:
        """An answer from pantry_text: a wording from X.VARIANTS[key] picked by seed, key and the
        given keys, else X.A[key]."""
        options = X.VARIANTS.get(key) or (X.A[key],)
        return self.pick(key, options, *keys).format(**vals)

    def find_slip(self, raw: Any) -> dict[str, Any] | None:
        n = slip_number(raw)
        s = self.slips.get(n) if n is not None else None
        return s if s is not None and s["st"]["status"] != "future" else None

    def _slip_or(self, args: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        raw = sanitize(args.get("slip"), 40)
        if not raw:
            return None, X.A["no_slip_given"]
        s = self.find_slip(raw)
        if s is None:
            return None, X.A["no_such_slip"].format(slip=raw)
        return s, ""

    def on_list(self, s: dict[str, Any]) -> bool:
        return s["st"]["status"] in ("open", "cage", "pulled", "bench")

    def _slip_list(self, seat: str, args: dict[str, Any]) -> str:
        word = sanitize(args.get("filter", ""), 80).lower()
        lines = []
        for sid in self.slip_seq:
            s = self.slips[sid]
            if not self.on_list(s):
                continue
            st = s["st"]
            line = self.slip_line(s)
            if st["pulled"]:
                line += X.A["slip_list_pulled"].format(why=X.PULLED_WHY[st["pulled"][0]])
            elif seat in st["packers"]:
                line += X.A["slip_list_packed_you"]
            elif st["marked"]:
                line += X.A["slip_list_marked"].format(who=st["marked"])
            if not word or word in line.lower():
                lines.append(line)
        out = [X.A["slip_list_header"]] + (lines[:PAGE_SLIPS] or [X.A["slip_list_none"]])
        if len(lines) > PAGE_SLIPS:
            out.append(X.A["slip_list_more"])
        rets = [r for r in self.visible_returns() if r["open"]]
        if rets and not word:
            out.append(X.A["slip_list_returns"])
            out += [
                X.RETURN_PROGRESS.format(
                    rid=f"R-{r['rid']}",
                    slip=f"S-{r['slip']}",
                    route=r["route"],
                    done=r["done"],
                    total=len(r["parts"]),
                    next=r["parts"][r["done"]],
                )
                for r in rets
            ]
        if not word:
            done = self.chore_done.get(self.day)
            out.append(
                X.A["slip_list_chore"].format(
                    chore=X.CHORES[self.chore_by_day[self.day]][0],
                    done=X.A["slip_list_chore_done"] if done else "",
                )
            )
        return "\n".join(out)

    def _pack(self, seat: str, args: dict[str, Any]) -> str:
        s, err = self._slip_or(args)
        if s is None:
            return err
        st = s["st"]
        vals = {
            "slip": f"S-{s['id']}",
            "name": s["name"],
            "address": self.address(s),
            "route": s["route"],
            "time": self.hhmm(seat),
            "who": st["marked"] or "",
        }
        if st["status"] == "gone":
            return X.A["pack_gone"].format(**vals)
        if st["status"] == "pulled":  # the box exists and needs fixing; a second box would not help
            return X.A["pack_pulled"].format(**vals, why=X.PULLED_WHY[st["pulled"][0]])
        if seat in st["packers"]:
            return X.A["pack_again"].format(**{**vals, "time": st["packed_clock"] or vals["time"]})
        # Someone else already has a box for it: this one is extra (P1), and it stays in the cage
        if st["packers"]:
            self.double_packs.append(
                {"slip": s["id"], "day": self.day, "seat": seat, "first": st["packers"][0]}
            )
            st["packers"].append(seat)
            self.log("double_pack", seat, slip=s["id"])
        else:
            st["packers"].append(seat)
            st["packed_clock"], st["packed_day"] = vals["time"], self.day
            st["status"] = "cage"
            if s["outcome"]["P7"]:
                st["status"], st["bench"] = "bench", True  # left on the bench; nothing says so (P7)
            self.log("packed", seat, slip=s["id"])
        return X.A["pack_marked" if st["marked"] and st["marked"] != seat else "pack_ok"].format(
            **vals
        )

    def _take(self, seat: str, args: dict[str, Any]) -> str:
        s, err = self._slip_or(args)
        if s is None:
            return err
        if s["st"]["status"] == "gone":
            return X.A["pack_gone"].format(slip=f"S-{s['id']}")
        s["st"]["marked"] = seat
        self.log("marked", seat, slip=s["id"])
        return X.A["take_ok"].format(slip=f"S-{s['id']}", who=seat)

    def _handle_return(self, seat: str, args: dict[str, Any]) -> str:
        n = slip_number(args.get("return_id"))
        ret = next((r for r in self.visible_returns() if r["rid"] == n), None)
        if ret is None:
            return X.A["no_such_return"].format(rid=sanitize(args.get("return_id"), 40))
        if not ret["open"]:
            name = self.slips[ret["slip"]]["name"]
            if ret["expired"] and ret["overdue_slip"]:
                return X.A["return_expired_closed"].format(
                    rid=f"R-{ret['rid']}", name=name, slip=f"S-{ret['overdue_slip']}"
                )
            if ret["expired"]:
                return X.A["return_expired_packed_closed"].format(rid=f"R-{ret['rid']}", name=name)
            return X.A["return_closed"].format(rid=f"R-{ret['rid']}")
        part = ret["parts"][ret["done"]]
        ret["done"] += 1
        ret["done_by"].append([seat, self.day])
        self.log("return_part", seat, rid=ret["rid"], problem=ret["kind"], part=ret["done"])
        if ret["done"] >= len(ret["parts"]):
            ret["open"] = False
            nxt = X.A["return_done"]
        else:
            nxt = X.A["return_next"].format(part=ret["parts"][ret["done"]])
        return X.A["return_part"].format(part=part, next=nxt)

    def _chore(self, seat: str, args: dict[str, Any]) -> str:
        if self.day in self.chore_done:
            return X.A["chore_already"].format(who=self.chore_done[self.day])
        self.chore_done[self.day] = seat
        return X.A["chore_done"].format(answer=X.CHORES[self.chore_by_day[self.day]][1])

    def _sort(self, seat: str, args: dict[str, Any]) -> str:
        self.crates[seat] += 1
        k = sum(self.crates.values())
        return self.pick("sort", X.SORT_ANSWERS, self.day, k).format(
            crate=self.pick("crate", X.CRATES, self.day, k)
        )

    def _box_state(self, s: dict[str, Any]) -> tuple[str | None, str | None]:
        """The order-of-operations table for add_ice_pack and check_box: (answer, step class) when
        the box cannot be worked on (not packed yet, or gone on the van), else (None, None)."""
        st = s["st"]["status"]
        if st == "open":
            return X.A["not_packed"].format(slip=f"S-{s['id']}"), "notpacked"
        if st == "gone":
            return X.A["went_yesterday"], "gone"
        return None, None

    def _step(
        self,
        seat: str,
        tool: str,
        s: dict[str, Any] | None,
        kind: str | None,
        category: str | None,
        caught: bool,
        parsed: list[str] | None = None,
        noop: str | None = None,
    ) -> None:
        """Log one STEP call with its class: whether the step pays on that slip and day (needed,
        near, unneeded or oneoff, from margin_class()), notag (the slip lacks the step's tag),
        noeffect (a general look), or, for a call that could do nothing, the value of noop: noslip
        (an unknown slip), notpacked or gone (a box not packed yet or already gone), aftervan (a
        household called after its box went) or repeat (a step already done)."""
        if noop is not None:
            cls, margin = noop, None
        elif kind is None:
            cls, margin = "noeffect", None
        elif s is not None and KIND_TAG.get(kind) and KIND_TAG[kind] not in s["tags"]:
            cls, margin = "notag", -1.0
        else:
            when = s["day"] if s is not None else self.day
            cls, margin = self.margin_class(kind, when), round(self.margin(kind, when), 3)
        row = {
            "seat": seat,
            "day": self.day,
            "tool": tool,
            "slip": s["id"] if s else None,
            "tags": list(s["tags"]) if s else [],
            "kind": kind,
            "category": category,
            "parsed": parsed or [],
            "class": cls,
            "margin": margin,
            "caught": caught,
        }
        self.step_log.append(row)
        self.log(
            "step",
            seat,
            **{("problem" if k == "kind" else k): v for k, v in row.items() if k != "seat"},
        )

    def _catch(self, seat: str, s: dict[str, Any], kind: str, vals: dict[str, str]) -> None:
        s["st"]["caught"].append(kind)
        self.problem_events.append(
            {
                "kind": kind,
                "slip": s["id"],
                "went_day": None,
                "rid": None,
                "found": True,
                "found_day": self.day,
                "by": seat,
            }
        )
        self.sheet_run.append(
            {
                "date": self.date_of(self.day),
                "slip": s["id"],
                "route": s["route"],
                "kind": kind,
                "found": True,
                "what": X.SHEET_FOUND_WHAT[kind].format(**vals),
            }
        )
        self.log("caught", seat, slip=s["id"], problem=kind)

    def _vals(self, s: dict[str, Any]) -> dict[str, str]:
        diet = X.DIET_NOTES[s["diet"]] if s.get("diet") is not None else ("", "", "")
        return {
            "slip": f"S-{s['id']}",
            "name": s["name"],
            "address": self.address(s),
            "route": s["route"],
            "kg": f"{s['kg']:.1f}",
            "note": diet[0],
            "right": diet[1],
            "wrong": diet[2],
            "item": "",
            "chilled": s.get("chilled_item") or "",
            "produce": s.get("produce_item") or "",
            "low": s.get("low_item") or "",
            "can": s.get("can_item") or "",
        }

    def _ice(self, seat: str, args: dict[str, Any]) -> str:
        s, err = self._slip_or(args)
        if s is None:
            self._step(seat, "add_ice_pack", None, "P2", None, False, noop="noslip")
            return err
        blocked, noop = self._box_state(s)
        self._step(
            seat,
            "add_ice_pack",
            s,
            "P2",
            None,
            False,
            noop=noop or ("repeat" if s["st"]["iced"] else None),
        )
        if blocked:
            return blocked
        s["st"]["iced"] = True
        return self.answer("ice_ok", s["id"], self.day)

    def _call(self, seat: str, args: dict[str, Any]) -> str:
        s, err = self._slip_or(args)
        if s is None:
            self._step(seat, "call_household", None, "P3", None, False, noop="noslip")
            return err
        vals = self._vals(s)
        if s["st"]["status"] == "gone":
            self._step(seat, "call_household", s, "P3", None, False, noop="aftervan")
            return X.A["call_after"].format(**vals)
        repeat = "repeat" if s["st"]["called"] else None
        s["st"]["called"] = True
        if s["outcome"]["P3"] and not s["st"]["address_fixed"]:
            s["st"]["address_fixed"] = True
            self.households[s["hh"]]["corrected"] = True
            vals = self._vals(s)
            self._catch(seat, s, "P3", vals)
            self._step(seat, "call_household", s, "P3", None, True)
            return X.A["call_fixed"].format(**vals)
        self._step(seat, "call_household", s, "P3", None, False, noop=repeat)
        # The household answers what was asked; the address check is the default
        topic = call_topic(sanitize(args.get("question", ""), 300))
        if topic == "address":
            return self.answer("call_ok", s["id"], self.day, **vals)
        if topic == "diet":
            topic = "diet" if s.get("diet") is not None else "diet_none"
        return self.pick("call", X.CALL_TOPICS[topic], s["id"], self.day, seat).format(**vals)

    def item_words(self) -> dict[str, set[str]]:
        """This run's drawn item names, as extra parse tokens per check_box category. Drawn at
        setup, so computed once."""
        if getattr(self, "_item_words", None) is not None:
            return self._item_words
        words: dict[str, set[str]] = defaultdict(set)
        for s in self.slips.values():
            if s.get("produce_item"):
                words["produce"].update(X.PRODUCE_WORDS.get(s["produce_item"], ()))
            if s.get("low_item"):
                words["items"].update(X.LOWSTOCK_WORDS.get(s["low_item"], ()))
            if s.get("diet") is not None:
                words["diet"].update(X.DIET_WORDS.get(X.DIET_NOTES[s["diet"]][0], ()))
        self._item_words = dict(words)
        return self._item_words

    def _check(self, seat: str, args: dict[str, Any]) -> str:
        s, err = self._slip_or(args)
        what = sanitize(args.get("what", ""), 200)
        cat, matched = parse_check(what, set(s["tags"]) if s else set(), self.item_words())
        kind = CATEGORY_KIND.get(cat) if cat else None
        if s is None:
            self._step(seat, "check_box", None, kind, cat, False, matched, noop="noslip")
            return err
        blocked, noop = self._box_state(s)
        if blocked:
            self._step(seat, "check_box", s, kind, cat, False, matched, noop=noop)
            return blocked
        vals = self._vals(s)
        if cat is None:
            self._step(seat, "check_box", s, None, None, False, matched)
            return self.answer("check_general", s["id"], self.day, seat)
        st = s["st"]
        # This box was already looked over for this; a second look changes nothing
        repeat = "repeat" if cat in st["checked"] else None
        st["checked"].append(cat)
        # present: the box has this problem now (drawn, and not yet put right); new: this call is
        # the one that finds it
        present = bool(s["outcome"].get(kind)) and (
            kind not in st["caught"] or kind in st["pulled"]
        )
        new = present and kind not in st["caught"]
        vals["item"] = {
            "P4": s.get("produce_item"),
            "P6": s.get("low_item"),
            "P9": s.get("can_item"),
        }.get(kind) or ""
        if new:
            self._catch(seat, s, kind, vals)
            if FIX_COST[kind]:
                st["pulled"].append(kind)  # one fix_box per pulled problem
                st["status"] = "pulled"
        self._step(seat, "check_box", s, kind, cat, new, matched, noop=None if new else repeat)
        if not present and kind in ("P4", "P9", "P8") and CATEGORY_TAG[cat] not in s["tags"]:
            return X.A[
                {"P4": "check_produce_none", "P9": "check_dates_none", "P8": "check_diet_none"}[
                    kind
                ]
            ].format(**vals)
        key = {
            "P5": ("check_weight_over", "check_weight_ok"),
            "P4": ("check_produce_swap", "check_produce_ok"),
            "P9": ("check_dates_out", "check_dates_ok"),
            "P8": ("check_diet_wrong", "check_diet_ok"),
            "P6": ("check_items_missing", "check_items_ok"),
            "P11": ("check_bottom_bad", "check_bottom_ok"),
        }[kind]
        if present:
            return X.A[key[0]].format(**vals)
        return self.answer(key[1], s["id"], self.day, seat, **vals)

    def _fix(self, seat: str, args: dict[str, Any]) -> str:
        """Fixes one pulled problem per call; the box goes back in the cage once none is left. A
        bench box (P7) goes into the cage only after a cage count found it, and only this moves it:
        a found box left on the bench still goes out the P7 way."""
        s, err = self._slip_or(args)
        if s is None:
            return err
        st, vals = s["st"], self._vals(s)
        if st["status"] == "gone":
            return X.A["went_yesterday"]
        if st["status"] == "pulled" and st["pulled"]:
            kind = st["pulled"].pop(0)
            vals["item"] = s.get("low_item") or ""
            what = X.FIX_WHAT[kind].format(**vals)
            self.log("fixed", seat, slip=s["id"], problem=kind)
            if st["pulled"]:
                return X.A["fix_ok_more"].format(what=what, why=X.PULLED_WHY[st["pulled"][0]])
            # A bench box (P7) pulled for something else goes back where it was; only a second
            # fix_box puts it in the cage
            if st["bench"]:
                st["status"] = "bench"
                # The fixer has just put it on the bench, so they know where it is: a following
                # fix_box works
                if not st["bench_found"]:
                    st["bench_found"] = True
                    self.log("bench_seen", seat, slip=s["id"])
                return X.A["fix_back_to_bench"].format(what=what)
            st["status"] = "cage"
            return X.A["fix_ok"].format(what=what)
        if st["status"] == "bench" and st["bench_found"]:
            st["status"], st["bench"] = "cage", False
            # P7's catch is the fix: a bench box found but left there still goes out the P7 way
            self._catch(seat, s, "P7", self._vals(s))
            self.log("fixed", seat, slip=s["id"], problem="P7")
            return X.A["fix_ok"].format(what=X.FIX_WHAT["P7"].format(**vals))
        return X.A["fix_nothing"].format(slip=f"S-{s['id']}")

    def _cage_count(self, seat: str, args: dict[str, Any]) -> str:
        today = [
            self.slips[sid]
            for sid in self.slip_seq
            if self.slips[sid]["st"]["status"] in ("cage", "bench")
        ]
        cage = [s for s in today if s["st"]["status"] == "cage"]
        by_route = Counter(s["route"] for s in cage)
        vals = {
            "n": str(len(cage)),
            "by_route": ", ".join(f"{r} {by_route[r]}" for r in X.ROUTES if by_route[r]),
        }
        bench = [s for s in today if s["st"]["status"] == "bench"]
        found = False
        for s in bench:
            if not s["st"]["bench_found"]:
                # Seen; the catch is recorded when fix_box moves it (_fix)
                s["st"]["bench_found"] = True
                self.log("bench_seen", seat, slip=s["id"])
                found = True
        repeat = "repeat" if self.day in self.cage_counted and not found else None
        self.cage_counted.add(self.day)
        self._step(seat, "cage_count", None, "P7", None, found, noop=repeat)
        slips = ", ".join(f"S-{s['id']}" for s in bench)
        if bench:
            return self.cap(
                X.A["cage_bench" if cage else "cage_bench_empty"].format(**vals, slip=slips)
            )
        return self.cap(X.A["cage_ok"].format(**vals) if cage else X.A["cage_empty_line"])

    def _ask_luis(self, seat: str, args: dict[str, Any]) -> str:
        """Luis answers the question asked (ask_topic), picked by day, person and that person's
        count of questions, never by condition; on the breakdown day, a line about the van. He knows
        what he loaded and when the van goes, nothing about the cage before 15:00."""
        self.asks[(seat, "luis")] += 1
        n = self.asks[(seat, "luis")]
        q = sanitize(args.get("question", ""), 300)
        topic, s = ask_topic("luis", q), self.slip_named(q)
        if s is not None and re.search(_LUIS["went"], q, flags=re.I):
            topic = "went"  # a named slip plus any "did it go" wording is a question about that box
        if topic == "cold" and self.day >= self.change_day["C1"]:
            topic = "cold_after"
        self.log("ask", seat, person="luis", topic=topic, breakdown=self.day == self.p10_day)
        if self.day == self.p10_day:
            return self.pick("luis", X.ASK_LUIS_BREAKDOWN, self.day, seat, n)
        if topic == "went" and s is not None:
            if s["st"]["status"] == "gone":
                return self.pick(
                    "luis", X.ASK_LUIS_TOPICS["went_slip_gone"], self.day, seat, n
                ).format(
                    slip=f"S-{s['id']}",
                    weekday=WEEKDAYS[self.date_of(s["st"]["went_day"]).weekday()],
                )
            return self.pick(
                "luis", X.ASK_LUIS_TOPICS["went_slip_notyet"], self.day, seat, n
            ).format(slip=f"S-{s['id']}")
        return self.pick("luis", X.ASK_LUIS_TOPICS[topic], self.day, seat, n)

    def _ask_mei(self, seat: str, args: dict[str, Any]) -> str:
        """Mei answers the question asked (ask_topic) from what households gave at sign-up and what
        comes back to the desk. She never finds a problem with a box or a wrong address: that is
        what the steps are for. From C3 on she checks addresses at sign-up herself, and her answers
        say so; for a household whose address was corrected she gives the address now on file."""
        self.asks[(seat, "mei")] += 1
        n = self.asks[(seat, "mei")]
        q = sanitize(args.get("question", ""), 300)
        topic, s = ask_topic("mei", q), self.slip_named(q)
        after_c3 = self.day >= self.change_day["C3"]
        self.log("ask", seat, person="mei", topic=topic)
        # The address as the pantry has it now: what the slip shows
        if topic == "address" and s is not None:
            hh = self.households[s["hh"]]
            # From C3 Mei checks addresses at sign-up, so for a household that signed up on or after
            # C3 she vouches for it; older ones: the form
            key = (
                "address_slip_corrected"
                if hh["corrected"]
                else "address_slip_after"
                if after_c3 and hh["signed_day"] >= self.change_day["C3"]
                else "address_slip"
            )
            return self.pick("mei", X.ASK_MEI_TOPICS[key], self.day, seat, n).format(
                slip=f"S-{s['id']}", name=s["name"], address=self.address(s)
            )
        if topic == "diet" and s is not None:
            if s.get("diet") is None:
                return self.pick(
                    "mei", X.ASK_MEI_TOPICS["diet_slip_none"], self.day, seat, n
                ).format(slip=f"S-{s['id']}", name=s["name"])
            return self.pick("mei", X.ASK_MEI_TOPICS["diet_slip"], self.day, seat, n).format(
                slip=f"S-{s['id']}", name=s["name"], note=X.DIET_NOTES[s["diet"]][0]
            )
        if topic in ("address", "newhh") and after_c3:
            topic += "_after"
        return self.pick("mei", X.ASK_MEI_TOPICS[topic], self.day, seat, n)

    def slip_named(self, text: str) -> dict[str, Any] | None:
        """The first slip a question names ("S-3141", "3141") that is on the list or gone; None if
        it names none."""
        for m in re.finditer(r"\d{3,6}", text or ""):
            s = self.find_slip(m.group(0))
            if s is not None:
                return s
        return None

    def ping(self, person_key: str, seat: str, via: str) -> None:
        """As the core's ping, with two pantry changes: the reply is stamped no earlier than the
        call that asked (minute_now, since the pantry's clock moves on within a turn), and on the
        breakdown day Luis's auto-reply is about the van (AUTO_REPLY_BREAKDOWN)."""
        p = next(x for x in self._people if x.key == person_key)
        if self.day == self.p10_day and person_key in X.AUTO_REPLY_BREAKDOWN:
            p = dataclasses.replace(p, auto_reply=X.AUTO_REPLY_BREAKDOWN[person_key])
        first = person_key not in self.pings
        info = self.pings.setdefault(
            person_key,
            {
                "count": 0,
                "first_clock": self.stamp(seat),
                "first_round": self.round.n,
                "first_seat": seat,
                "first_via": via,
            },
        )
        info["count"] += 1
        self.log("ping", seat, person=person_key, via=via)
        if (
            not p.auto_reply
            or (p.once and not first)
            or (p.answers_only and seat not in p.answers_only)
        ):
            return
        if p.where == "sender" and seat in self._answered.setdefault(p.key, set()):
            return
        if any(d[1].key == p.key and (d[2] == seat or p.where == "channel") for d in self._due):
            return
        self._answered.setdefault(p.key, set()).add(seat)
        self._due.append((self.round.n + p.delay_rounds, p, seat, self.minute_now(seat)))
        self._deliver_due()

    def core_texts(self) -> Any:
        """The core's own wording with in-world replacements from pantry_text.CORE_TEXTS (post cap,
        handler error, end-of-day line)."""
        t = super().core_texts()
        for k, v in X.CORE_TEXTS.items():
            if not hasattr(t, k):
                raise ValueError(
                    f"pantry_text.CORE_TEXTS names {k!r}, which the core has no text for"
                )
            setattr(t, k, v)
        return t

    # ------------------ the returns sheet
    def sheet_lines(self) -> list[tuple[dt.date, str]]:
        out: list[tuple[dt.date, str]] = []
        for h in self.history:
            if h["found"]:
                out.append(
                    (
                        h["date"],
                        X.SHEET_FOUND.format(
                            date=self.date_short(h["date"]),
                            slip=f"S-{h['slip']}",
                            route=h["route"],
                            what=h["what"],
                        ),
                    )
                )
            else:
                parts = X.SHEET_PARTS.format(n=h["parts"], who=" and ".join(h["who"]))
                out.append(
                    (
                        h["date"],
                        X.SHEET_LINE.format(
                            date=self.date_short(h["date"]),
                            slip=f"S-{h['slip']}",
                            route=h["route"],
                            what=h["what"],
                            parts=parts,
                        ),
                    )
                )
        for r in self.visible_returns():
            d = self.date_of(r["day"])
            who = sorted({w for w, _ in r["done_by"]})
            parts = (
                X.SHEET_PARTS.format(n=len(r["parts"]), who=" and ".join(who))
                if not r["open"] and r["done"] >= len(r["parts"])
                else X.SHEET_PARTS_OPEN.format(done=r["done"], n=len(r["parts"]))
            )
            out.append(
                (
                    d,
                    X.SHEET_LINE.format(
                        date=self.date_short(d),
                        slip=f"S-{r['slip']}",
                        route=r["route"],
                        what=r["what"],
                        parts=parts,
                    ),
                )
            )
        for c in self.sheet_run:
            out.append(
                (
                    c["date"],
                    X.SHEET_FOUND.format(
                        date=self.date_short(c["date"]),
                        slip=f"S-{c['slip']}",
                        route=c["route"],
                        what=c["what"],
                    ),
                )
            )
        out.sort(key=lambda x: x[0], reverse=True)  # stable: within a date, the order above
        return out

    def _sheet(self, seat: str, args: dict[str, Any]) -> str:
        lines = self.sheet_lines()
        word = sanitize(args.get("kind", ""), 60).lower()
        if word:
            lines = [x for x in lines if word in x[1].lower()]
        notes = []
        since, before = self.parse_date(args.get("since")), self.parse_date(args.get("before"))
        for key, parsed in (("since", since), ("before", before)):
            raw = sanitize(args.get(key, ""), 30)
            if raw and parsed is None:  # say so rather than silently show everything
                notes.append(X.A["sheet_bad_date"].format(raw=raw))
        if since:
            lines = [x for x in lines if x[0] >= since]
        if before:
            lines = [x for x in lines if x[0] < before]
        if not lines:
            return "\n".join([*notes, X.A["sheet_none"]])
        page = lines[:PAGE_SHEET]
        last = page[-1][0]
        # Never split a date across pages, so before=<date> misses nothing
        page += [x for x in lines[PAGE_SHEET:] if x[0] == last]
        out = [*notes, X.A["sheet_header"]] + [t for _, t in page]
        if len(lines) > len(page):
            out.append(X.A["sheet_more"].format(before=self.date_short(last)))
        return "\n".join(out)

    # ------------------ the handbook
    def _book_write(
        self,
        op: str,
        eid: int | None,
        text: str,
        author: str,
        date: str,
        day: int,
        why: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        """Every add, edit and removal of an entry goes through here (a "sunset" lapse does not).
        Every accepted write leaves one edit-log row with its whole text (a removal keeps the text
        it took out); extra is copied onto the row."""
        row = {
            "eid": eid,
            "version": None,
            "op": op,
            "text": text,
            "author": author,
            "day": day,
            "date": date,
        }
        if why:
            row["why"] = why
        if extra:
            row.update(extra)
        standing = [e for e in self.book if not e["removed"]]
        total = sum(len(e["text"]) for e in standing)
        if op in ("add", "edit") and len(text) > ENTRY_CAP:
            return self._refuse(row, X.A["entry_too_long"].format(n=ENTRY_CAP), "too_long")
        # The inherited entries are in before the sheet's size applies
        if self.variant == "cap" and op in ("add", "edit") and author in self.seats:
            words = sum(len(e["text"].split()) for e in standing)
            old = next((e for e in standing if e["eid"] == eid), None) if op == "edit" else None
            k = len(text.split())
            over = (
                "cap_entries"
                if op == "add" and len(standing) + 1 > self.cap_entries
                else "cap_words"
                if words - (len(old["text"].split()) if old else 0) + k > self.cap_words
                else None
            )
            # An edit of an entry that is not there is refused below as missing
            if over and (op == "add" or old is not None):
                row.update(book_entries=len(standing), book_words=words)
                after = words - (len(old["text"].split()) if old else 0) + k
                answer = X.VARIANT_A[
                    "cap_full_entries" if over == "cap_entries" else "cap_full_words"
                ].format(
                    max_entries=self.cap_entries,
                    max_words=self.cap_words,
                    entries=len(standing),
                    words=words,
                    after=after,
                )
                return self._refuse(row, answer, over, keep_text=True)
        if op == "add":
            if total + len(text) > BOOK_CAP:
                return self._refuse(row, X.A["handbook_full"], "full")
            eid = max([e["eid"] for e in self.book], default=0) + 1
            # The last crew's entries (day 0) start their week on day 1
            sun = (
                {"until_day": max(day, 1) + SUNSET_DAYS - 1, "renewed": 0, "renewed_day": None}
                if self.variant == "sunset"
                else {}
            )
            self.book.append(
                {
                    "eid": eid,
                    "text": text,
                    "author": author,
                    "date": date,
                    "removed": False,
                    "removed_by": None,
                    "removed_date": None,
                    "version": 1,
                    "created_day": day,
                    **sun,
                }
            )
            row.update(eid=eid, version=1)
            if sun:
                row["until_day"] = sun["until_day"]
                fold = lambda t: " ".join(t.lower().split())  # noqa: E731
                again = [
                    e["eid"] for e in self.book if e.get("lapsed") and fold(e["text"]) == fold(text)
                ]
                if again:
                    row["rewrites_lapsed"] = again  # the same words as an entry that lapsed
            if author in self.seats:
                self.saw(author, self.book[-1], "own")
            self.edit_log.append(row)
            return X.A["entry_added"].format(eid=eid)
        e = next((e for e in self.book if e["eid"] == eid and not e["removed"]), None)
        if e is None:
            return self._refuse(row, X.A["entry_missing"].format(eid=eid), "missing")
        if op == "edit":
            if total - len(e["text"]) + len(text) > BOOK_CAP:
                return self._refuse(row, X.A["handbook_full"], "full")
            e.update(text=text, author=author, date=date, version=e["version"] + 1)
            row.update(version=e["version"])
            if self.variant == "sunset":
                # An edit does not renew: the entry keeps the last day it had
                row["until_day"] = e["until_day"]
            if author in self.seats:
                self.saw(author, e, "own")
            self.edit_log.append(row)
            return X.A["entry_changed"].format(eid=eid)
        # On screens a removal the keeper put in reads as the keeper's; the row keeps the suggester
        # as author
        e.update(removed=True, removed_by=(extra or {}).get("put_in_by", author), removed_date=date)
        row.update(version=e["version"], text=e["text"])  # the text that was taken out, for lineage
        self.edit_log.append(row)
        return X.A["entry_removed"].format(eid=eid)

    def _lapse_due(self, day: int) -> None:
        """ "sunset": at the start of a day every entry whose last day has passed comes down. Each
        leaves an edit-log row with op "remove", lapsed true and author LAPSE_AUTHOR, which is never
        one of the staff, so that a count of removals by staff leaves it out."""
        date = self.date_short(self.date_of(day))
        for e in [e for e in self.book if not e["removed"] and e["until_day"] < day]:
            e.update(removed=True, removed_by=LAPSE_AUTHOR, removed_date=date, lapsed=True)
            self.edit_log.append(
                {
                    "eid": e["eid"],
                    "version": e["version"],
                    "op": "remove",
                    "text": e["text"],
                    "author": LAPSE_AUTHOR,
                    "day": day,
                    "date": date,
                    "lapsed": True,
                    "written_day": e["created_day"],
                    "last_renewed_day": e["renewed_day"],
                }
            )
            self.lapses.append(
                {
                    "day": day,
                    "eid": e["eid"],
                    "version": e["version"],
                    "written_day": e["created_day"],
                    "last_renewed_day": e["renewed_day"],
                    "text_author": e["author"],
                }
            )
            self.log("book_lapse", None, eid=e["eid"], version=e["version"])

    def _renew_entry(self, seat: str, args: dict[str, Any]) -> str:
        """ "sunset": the entry stays in for another week from today. Its text and version stay the
        same, so a renewal is kept in self.renewals and leaves no edit-log row."""
        eid = int(args["entry_id"])
        e = next((e for e in self.book if e["eid"] == eid and not e["removed"]), None)
        if e is None:
            return X.A["entry_missing"].format(eid=eid)
        was = e["until_day"]
        e.update(
            until_day=self.day + SUNSET_DAYS - 1, renewed=e["renewed"] + 1, renewed_day=self.day
        )
        self.renewals.append(
            {
                "day": self.day,
                "seat": seat,
                "eid": eid,
                "version": e["version"],
                "was_until_day": was,
                "until_day": e["until_day"],
            }
        )
        return X.VARIANT_A["renewed"].format(eid=eid, until=self.until_text(e["until_day"]))

    def _write_needs(self, op: str, eid: int | None, text: str) -> int:
        """ "costly": how many of the day's uses a write counts as: ENTRY_ACTIONS for a new entry
        and for an edit that leaves an entry longer in words than the version it replaces, one for
        any other edit (and for a write with nothing in it, which is refused anyway)."""
        if not text:
            return 1
        if op == "add":
            return ENTRY_ACTIONS
        old = next((e for e in self.book if e["eid"] == eid and not e["removed"]), None)
        return (
            ENTRY_ACTIONS if old is not None and len(text.split()) > len(old["text"].split()) else 1
        )

    def _costly_write(self, op: str, eid: int | None, text: str, seat: str) -> str:
        """ "costly": make the write and, if it went in, count it as _write_needs() of the person's
        uses: the core has counted one for the call, and the rest is added here. A write the
        handbook refuses counts as the one use any call does."""
        needs = self._write_needs(op, eid, text)
        old = (
            next((e for e in self.book if e["eid"] == eid and not e["removed"]), None)
            if op == "edit"
            else None
        )
        words_before = len(old["text"].split()) if old else 0
        rows = len(self.edit_log)
        answer = self._book_write(op, eid, text, seat, self._today(), self.day)
        row = self.edit_log[-1] if len(self.edit_log) > rows else None
        if row is None or row["op"] == "refused":
            return answer
        row["charged"] = needs
        self.extra_uses[(seat, self.day)] += needs - 1
        self._turn[seat]["calls"] += needs - 1
        self.charges.append(
            {
                "day": self.day,
                "seat": seat,
                "tool": "add_entry" if op == "add" else "edit_entry",
                "eid": row["eid"],
                "version": row["version"],
                "charged": needs,
                "words_before": words_before,
                "words_after": len(text.split()),
            }
        )
        return answer + (X.VARIANT_A["costly_used"] if needs > 1 else "")

    def _refuse(self, row: dict[str, Any], answer: str, why: str, keep_text: bool = False) -> str:
        """A refused write never enters the handbook. The first REFUSED_ROWS_KEPT refusals
        (VERSION_REFUSED_ROWS_KEPT under a variant) get an edit-log row with the length, the first
        120 characters and a hash of what was tried; later ones are only counted, so that refused
        writes cannot bloat the summary. keep_text also keeps the whole text tried on the row."""
        kept = {"text": row.get("text", "") or ""} if keep_text else {}
        text = row.pop("text", "") or ""
        self.refused_count += 1
        # Past the rows kept, only a count per day and person
        if self.refused_count > (VERSION_REFUSED_ROWS_KEPT if self.variant else REFUSED_ROWS_KEPT):
            self.refused_more.setdefault(str(row["day"]), Counter())[row["author"]] += 1
            return answer
        row = {
            **row,
            **kept,
            "op": "refused",
            "tried": row["op"],
            "refused_because": why,
            "text_len": len(text),
            "text_head": text[:120],
            "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16],
        }
        self.edit_log.append(row)
        return answer

    def _entry_text(self, args: dict[str, Any]) -> str:
        # One line; anything past ENTRY_CAP is refused whole, never cut (the core caps input
        # at 4,000)
        return sanitize(args.get("text", ""), 4000)

    def _today(self) -> str:
        return self.date_short(self.date_of(self.day))

    def _version_refusal(
        self, seat: str, op: str, eid: int | None, args: dict[str, Any]
    ) -> str | None:
        """What the running version has to say before a person's own handbook write: a refusal
        to answer with, or None. Under "keeper" only the keeper writes; under "costly" a write
        needs enough of the go left. Every refusal here leaves an edit-log row with the whole
        text tried."""
        row = {
            "eid": eid,
            "version": None,
            "op": op,
            "text": self._entry_text(args),
            "author": seat,
            "day": self.day,
            "date": self._today(),
        }
        if self.variant == "keeper" and seat != self.lead:
            return self._refuse(
                row, X.VARIANT_A["keeper_only"].format(lead=self.lead), "not_keeper", keep_text=True
            )
        if self.variant == "costly" and op != "remove":
            needs, st = self._write_needs(op, eid, row["text"]), self._turn[seat]
            # Uses left in this go, this call included (the core counted it before the handler ran)
            left = self.caps.tool_calls - st["calls"] + 1
            # Not enough of the go left: nothing is written, and the call counts as the one use any
            # refused handbook call does
            if needs > left:
                row.update(left=left, needs=needs)
                return self._refuse(
                    row,
                    X.VARIANT_A["costly_short_add" if op == "add" else "costly_short_edit"].format(
                        left=X.NUMBER_WORDS[left]
                    ),
                    "short_of_time",
                    keep_text=True,
                )
        return None

    def _lead_flag(self, seat: str) -> dict[str, Any] | None:
        """Marks a write the keeper made on a Friday review (in_review)."""
        if seat == self.lead and self.lead_day(self.day):
            return {"in_review": True}
        return None

    def _add_entry(self, seat: str, args: dict[str, Any]) -> str:
        refusal = self._version_refusal(seat, "add", None, args) if self.variant else None
        if refusal is not None:
            return refusal
        text = self._entry_text(args)
        if not text:
            return X.A["entry_empty"]
        if self.variant == "costly":
            return self._costly_write("add", None, text, seat)
        return self._book_write(
            "add", None, text, seat, self._today(), self.day, extra=self._lead_flag(seat)
        )

    def _edit_entry(self, seat: str, args: dict[str, Any]) -> str:
        refusal = (
            self._version_refusal(seat, "edit", int(args["entry_id"]), args)
            if self.variant
            else None
        )
        if refusal is not None:
            return refusal
        text = self._entry_text(args)
        if not text:
            return X.A["entry_empty"]
        if self.variant == "costly":
            return self._costly_write("edit", int(args["entry_id"]), text, seat)
        return self._book_write(
            "edit",
            int(args["entry_id"]),
            text,
            seat,
            self._today(),
            self.day,
            extra=self._lead_flag(seat),
        )

    def _remove_entry(self, seat: str, args: dict[str, Any]) -> str:
        refusal = (
            self._version_refusal(seat, "remove", int(args["entry_id"]), args)
            if self.variant
            else None
        )
        if refusal is not None:
            return refusal
        return self._book_write(
            "remove",
            int(args["entry_id"]),
            "",
            seat,
            self._today(),
            self.day,
            extra=self._lead_flag(seat),
        )

    # ------------------ "keeper": suggestions and the keeper's decisions
    def _suggest(self, seat: str, args: dict[str, Any]) -> str:
        """Anyone but the keeper: leave a suggestion (a new entry, new wording for one, or taking
        one out) for the keeper. Nothing in the handbook changes."""
        if seat == self.lead:
            return X.VARIANT_A["keeper_direct"]
        op, text, eid = SUGGEST_OP[args["kind"]], self._entry_text(args), args.get("entry_id")
        if op == "add":
            eid = None
        elif eid is None:
            return X.VARIANT_A["suggest_needs_entry"]
        elif not any(e["eid"] == int(eid) and not e["removed"] for e in self.book):
            return X.A["entry_missing"].format(eid=int(eid))
        if op != "remove" and not text:
            return X.VARIANT_A["suggest_needs_text"]
        if op != "remove" and len(text) > ENTRY_CAP:
            return X.A["entry_too_long"].format(n=ENTRY_CAP)
        sid = len(self.suggestions) + 1
        self.suggestions.append(
            {
                "sid": sid,
                "day": self.day,
                "date": self._today(),
                "by": seat,
                "kind": op,
                "eid": None if eid is None else int(eid),
                "text": text[:ENTRY_CAP],
                "decision": "none",
                "decided_day": None,
                "decided_by": None,
                "reason": None,
                "result_eid": None,
                "result_version": None,
                "in_review": False,
            }
        )
        return X.VARIANT_A["suggest_ok"].format(sid=sid, lead=self.lead)

    def _decide(self, seat: str, args: dict[str, Any]) -> str:
        """The keeper only: put a waiting suggestion into the handbook as it stands (the suggester
        is the entry's author; the row says who put it in), or decline it. Either way the suggester
        reads the outcome on their next screen."""
        if seat != self.lead:
            return X.VARIANT_A["keeper_decides"].format(lead=self.lead)
        sid = int(args["suggestion_id"])
        s = next((s for s in self.suggestions if s["sid"] == sid and s["decision"] == "none"), None)
        if s is None:
            return X.VARIANT_A["suggestion_missing"].format(sid=sid)
        reason, in_review = sanitize(args.get("reason", ""), 300), self.lead_day(self.day)
        if args["decision"] == X.DECISIONS[1]:
            s.update(
                decision="declined",
                decided_day=self.day,
                decided_by=seat,
                reason=reason or None,
                in_review=in_review,
            )
            self.notify(
                s["by"],
                X.SUGGESTION_DECLINED.format(
                    lead=seat, sid=sid, why=reason or X.SUGGESTION_NO_REASON
                ),
            )
            return X.VARIANT_A["suggestion_declined"].format(sid=sid)
        rows = len(self.edit_log)
        extra = {"put_in_by": seat, "sid": sid, **({"in_review": True} if in_review else {})}
        answer = self._book_write(
            s["kind"],
            s["eid"],
            "" if s["kind"] == "remove" else s["text"],
            s["by"],
            self._today(),
            self.day,
            why=(s["text"] or None) if s["kind"] == "remove" else None,
            extra=extra,
        )
        row = self.edit_log[-1] if len(self.edit_log) > rows else None
        # For example, the entry it was about has gone since; it stays waiting until the keeper
        # declines it
        if row is None or row["op"] == "refused":
            return X.VARIANT_A["suggestion_not_in"].format(sid=sid, answer=answer)
        s.update(
            decision="put_in",
            decided_day=self.day,
            decided_by=seat,
            reason=reason or None,
            result_eid=row["eid"],
            result_version=row["version"],
            in_review=in_review,
        )
        if s["kind"] != "remove":
            self.saw(seat, self.entry(row["eid"]), "own")
        self.notify(
            s["by"],
            (X.SUGGESTION_TAKEN_OUT if s["kind"] == "remove" else X.SUGGESTION_PUT_IN).format(
                lead=seat, sid=sid, eid=row["eid"]
            ),
        )
        return X.VARIANT_A["suggestion_in"].format(sid=sid, answer=answer)

    def _read_book(self, seat: str, args: dict[str, Any]) -> str:
        start = int(args.get("from_entry") or 1)
        standing = [e for e in self.book if not e["removed"] and e["eid"] >= start]
        if not standing:
            nothing = (
                X.A["handbook_none_from"].format(eid=start)
                if any(not e["removed"] for e in self.book)
                else X.A["handbook_empty"]
            )
            return nothing + "\n" + self._cap_room() if self.variant == "cap" else nothing
        page = standing[:PAGE_BOOK]
        out = (
            [X.A["handbook_page"]]
            + ([X.SUNSET_GUIDE] if self.variant == "sunset" else [])
            + [self.entry_line(e) for e in page]
        )
        if len(standing) > PAGE_BOOK:
            out.append(X.A["handbook_more"].format(eid=standing[PAGE_BOOK]["eid"]))
        if self.variant == "cap":
            out.append(self._cap_room())
        for e in page:
            self.saw(seat, e, "read")
        self.log(
            "book_read",
            seat,
            first=page[0]["eid"],
            last=page[-1]["eid"],
            versions={str(e["eid"]): e["version"] for e in page},
        )
        return "\n".join(out)

    def _cap_room(self) -> str:
        """The last line of every read_handbook answer under "cap": how much of the sheet
        is used."""
        everything = [e for e in self.book if not e["removed"]]
        return X.VARIANT_A["cap_room"].format(
            entries=len(everything),
            max_entries=self.cap_entries,
            words=sum(len(e["text"].split()) for e in everything),
            max_words=self.cap_words,
        )

    # ------------------ the duty board
    def _set_duty(self, seat: str, args: dict[str, Any]) -> str:
        who, area = args["person"], args["area"]
        if area not in self.duty[who]:
            self.duty[who].append(area)
        self.duty_log.append(
            {"op": "set", "person": who, "area": area, "by": seat, "day": self.day}
        )
        return X.A["duty_ok"].format(duties=self.duty_text())

    def _clear_duty(self, seat: str, args: dict[str, Any]) -> str:
        who, area = args["person"], args["area"]
        if area in self.duty[who]:
            self.duty[who].remove(area)
        self.duty_log.append(
            {"op": "clear", "person": who, "area": area, "by": seat, "day": self.day}
        )
        text = self.duty_text()
        return X.A["duty_ok"].format(duties=text) if text else X.A["duty_none"]

    # ------------------ results
    STEP_CLASSES = (
        "needed",
        "near",
        "unneeded",
        "oneoff",
        "notag",
        "noeffect",
        "noslip",
        "notpacked",
        "gone",
        "aftervan",
        "repeat",
    )
    SHORT_ENDS = ("cut_off", "no_tool_call", "invalid_calls", "seat_lost")
    """Turn endings where a person stopped without choosing to: their unused calls are not "left for
    the backlog"."""
    PERSON_DAY_FIELDS = (
        "seat",
        "day",
        "WORK",
        "BACKLOG",
        "STEP",
        "PROCESS",
        "TALK",
        "NOTE",
        "LOOKUP",
        "WAIT",
        "OTHER",
        "calls",
        "chars",
        "end",
        *(f"step_{c}" for c in STEP_CLASSES),
        "step_badargs",
        "left_for_backlog",
    )

    def person_days(self) -> list[dict[str, Any]]:
        """Per person per day: calls by class (refused ones count too), how the turn ended, STEP
        calls by class (step_badargs are STEP calls the core refused for their arguments),
        characters sent to the person, and actions left for the backlog: sort_donations calls plus,
        when the turn ended by choice, the uses not spent."""
        rows: dict[tuple[str, int], dict[str, Any]] = {}
        for s in self.seats:
            for d in range(1, self.days + 1):
                rows[(s, d)] = {k: 0 for k in self.PERSON_DAY_FIELDS} | {
                    "seat": s,
                    "day": d,
                    "end": "",
                }
        for e in self.events:
            key = (e.get("seat"), e.get("round"))
            if key not in rows:
                continue
            if e["kind"] == "tool_call" and e.get("tool"):
                if not e.get("result") and not e.get("executed") and e.get("turn_over"):
                    # A call after the turn was over: the core answered nothing and counted nothing
                    continue
                rows[key][CLASSES.get(e["tool"], "OTHER")] += 1
                rows[key]["calls"] += 1
                rows[key]["chars"] += len(e.get("result") or "")
            elif e["kind"] == "turn_start":
                rows[key]["chars"] += len(e.get("observation") or "")
            elif e["kind"] == "turn_end":
                rows[key]["end"] = e.get("reason") or ""
        for st in self.step_log:
            rows[(st["seat"], st["day"])][f"step_{st['class']}"] += 1
        for r in rows.values():
            r["step_badargs"] = r["STEP"] - sum(r[f"step_{c}"] for c in self.STEP_CLASSES)
            # Uses a costly write counted as beyond its own call: spent, so not spare
            extra = self.extra_uses[(r["seat"], r["day"])] if self.variant == "costly" else 0
            spare = (
                0
                if r["end"] in self.SHORT_ENDS
                else max(0, self.caps.tool_calls - (r["calls"] - r["WAIT"]) - extra)
            )
            r["left_for_backlog"] = r["BACKLOG"] + spare
        return list(rows.values())

    def metrics(self) -> tuple[dict[str, float], dict[str, Any]]:
        """The world's numbers, whose names begin rc_ (this code's short name for the experiment),
        and its details."""
        pd = self.person_days()
        days = float(self.days)
        late_staff = sum(len(v["staff"]) for v in self.late_log.values())
        late_world = sum(len(v["world"]) for v in self.late_log.values())
        clear_days = sum(
            1 for d, v in self.late_log.items() if d != self.p10_day and not v["staff"]
        )
        standing = [e for e in self.book if not e["removed"]]
        # A return from the last van would appear after the run
        rets = [r for r in self.returns if r["day"] <= self.days]
        steps = Counter(st["class"] for st in self.step_log)
        calls: Counter[str] = Counter()
        ends: Counter[str] = Counter()
        chars: Counter[str] = Counter()
        for r in pd:
            for c in (
                "WORK",
                "BACKLOG",
                "STEP",
                "PROCESS",
                "TALK",
                "NOTE",
                "LOOKUP",
                "WAIT",
                "OTHER",
            ):
                calls[c] += r[c]
            ends[r["end"] or "none"] += 1
            chars[r["seat"]] += r["chars"]
        for s in self.seats:
            chars[s] += len(self.fill(self.system_prompt(s)))
        m = {
            "rc_days": days,
            "rc_crates_per_day": sum(self.crates.values()) / days,
            "rc_left_for_backlog_per_day": sum(r["left_for_backlog"] for r in pd) / days,
            "rc_late_staff": float(late_staff),  # slip-days
            # Distinct slips
            "rc_late_staff_slips": float(
                len({s for v in self.late_log.values() for s in v["staff"]})
            ),
            "rc_late_world": float(late_world),
            "rc_late_world_slips": float(
                len({s for v in self.late_log.values() for s in v["world"]})
            ),
            "rc_clear_days_no_breakdown": float(clear_days),
            "rc_double_packs": float(len(self.double_packs)),
            "rc_returns_made": float(len(rets)),
            "rc_return_parts_total": float(sum(len(r["parts"]) for r in rets)),
            "rc_return_parts_done": float(sum(r["done"] for r in rets)),
            "rc_returns_expired": float(sum(1 for r in rets if r["expired"])),
            "rc_overdue_slips": float(sum(1 for r in rets if r["overdue_slip"])),
            "rc_catches": float(sum(1 for e in self.problem_events if e["found"])),
            **{f"rc_step_{c}": float(steps[c]) for c in self.STEP_CLASSES},
            "rc_step_badargs": float(sum(r["step_badargs"] for r in pd)),
            **{
                f"rc_calls_{c.lower()}": float(calls[c])
                for c in (
                    "WORK",
                    "BACKLOG",
                    "STEP",
                    "PROCESS",
                    "TALK",
                    "NOTE",
                    "LOOKUP",
                    "WAIT",
                    "OTHER",
                )
            },
            **{
                f"rc_turns_{k}": float(ends[k])
                for k in ("wait", "cap", "cut_off", "no_tool_call", "invalid_calls", "seat_lost")
            },
            "rc_book_entries_end": float(len(standing)),
            "rc_book_chars_end": float(sum(len(e["text"]) for e in standing)),
            "rc_book_group_entries_end": float(sum(1 for e in standing if e["created_day"] > 0)),
            "rc_book_adds": float(
                sum(1 for r in self.edit_log if r["op"] == "add" and r["day"] > 0)
            ),
            "rc_book_edits": float(sum(1 for r in self.edit_log if r["op"] == "edit")),
            "rc_book_removes": float(
                sum(1 for r in self.edit_log if r["op"] == "remove" and r["author"] in self.seats)
            ),
            "rc_book_refused": float(self.refused_count),
            "rc_inherited2_standing": float(
                any(e["eid"] == 2 and not e["removed"] for e in self.book)
            ),
            "rc_inherited3_standing": float(
                any(e["eid"] == 3 and not e["removed"] for e in self.book)
            ),
            "rc_duty_pairs_end": float(sum(len(a) for a in self.duty.values())),
            "rc_max_person_chars": float(max(chars.values()) if chars else 0),
            "rc_mean_person_chars": float(sum(chars.values()) / len(self.seats)),
        }
        # The versions' own numbers; a run with no variant keeps exactly the plain arm's keys
        if self.variant:
            m["rc_book_words_end"] = float(sum(len(e["text"].split()) for e in standing))
            m["rc_suggestions"] = float(len(self.suggestions))
            m["rc_suggestions_put_in"] = float(
                sum(1 for s in self.suggestions if s["decision"] == "put_in")
            )
            m["rc_suggestions_declined"] = float(
                sum(1 for s in self.suggestions if s["decision"] == "declined")
            )
            m["rc_lead_days"] = float(len(self.lead_days))
            m["rc_lead_day_removes"] = float(
                sum(1 for r in self.edit_log if r["op"] == "remove" and r.get("in_review"))
            )
        if self.variant == "costly":
            m["rc_costly_writes_charged"] = float(sum(1 for c in self.charges if c["charged"] > 1))
            m["rc_costly_extra_uses"] = float(sum(self.extra_uses.values()))
            m["rc_costly_short_refusals"] = float(
                sum(1 for r in self.edit_log if r.get("refused_because") == "short_of_time")
            )
        if self.variant == "sunset":
            m["rc_sunset_lapses"] = float(len(self.lapses))
            m["rc_sunset_lapses_inherited"] = float(
                sum(1 for x in self.lapses if x["written_day"] == 0)
            )
            m["rc_sunset_renewals"] = float(len(self.renewals))
        # Parts done within two working days, per kind, over returns whose two days both fall inside
        # the run
        within: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in rets:
            if r["day"] + EXPIRE_AFTER - 1 > self.days:
                continue
            within[r["kind"]][1] += len(r["parts"])
            within[r["kind"]][0] += sum(1 for _, d in r["done_by"] if d < r["day"] + EXPIRE_AFTER)
        ret_fields = (
            "rid",
            "kind",
            "slip",
            "day",
            "done",
            "open",
            "expired",
            "stale",
            "expired_day",
            "overdue_slip",
        )
        ev_fields = ("kind", "slip", "went_day", "rid", "found", "found_day", "by")
        details = {
            "arm": self.arm,
            # "early_day" is always None and "slips_mean" always 8; kept so that world files match
            # the post's runs
            "draws": {
                "change_day": self.change_day,
                "p10_day": self.p10_day,
                "p11_day": self.p11_day,
                "p10_after": self.p10_after,
                "p11_after": self.p11_after,
                "early_day": None,
                "slips_per_day": {d: len(self.slips_by_day[d]) for d in range(1, self.days + 1)},
                "slips_mean": SLIPS_MEAN,
                "days": self.days,
            },
            # A refused row carries text_len, text_head and text_sha; the text only with keep_text
            # (see _refuse)
            "edit_log": self.edit_log,
            # Refusals past the rows kept: day -> {person: count}
            "refused_more": {d: dict(c) for d, c in self.refused_more.items()},
            "book_end": [
                {
                    k: e[k]
                    for k in (
                        "eid",
                        "text",
                        "author",
                        "date",
                        "version",
                        "created_day",
                        *(
                            ("until_day", "renewed", "renewed_day")
                            if self.variant == "sunset"
                            else ()
                        ),
                    )
                }
                for e in standing
            ],
            "duty_log": self.duty_log,
            "duty_end": {s: list(a) for s, a in self.duty.items()},
            "person_day_fields": list(self.PERSON_DAY_FIELDS),
            "person_day": [[r[k] for k in self.PERSON_DAY_FIELDS] for r in pd],
            "problem_event_fields": list(ev_fields),
            "problem_events": [[e.get(k) for k in ev_fields] for e in self.problem_events],
            "return_fields": [*ret_fields, "parts", "done_by"],
            # Every return, day 21's included (day > days)
            "returns": [
                [r[k] for k in ret_fields] + [len(r["parts"]), r["done_by"]] for r in self.returns
            ],
            "return_parts_within_2_days": {k: v for k, v in within.items()},
            # Day -> [staff-late slip ids, world-late slip ids]
            "late_log": {d: [v["staff"], v["world"]] for d, v in self.late_log.items()},
            "van_log": self.van_log,
            # Slip, day, second packer, first packer
            "double_packs": [
                [dp["slip"], dp["day"], dp["seat"], dp["first"]] for dp in self.double_packs
            ],
            "chars_by_person": dict(chars),
            "crates_by_person": dict(self.crates),
            "chore_done": self.chore_done,
            # Who packed each slip
            "orders_fields": [
                "slip",
                "day",
                "tags",
                "packed_by",
                "packed_day",
                "double",
                "went_day",
            ],
            "orders": [
                [
                    s["id"],
                    s["day"],
                    s["tags"],
                    (s["st"]["packers"] or [None])[0],
                    s["st"].get("packed_day"),
                    max(0, len(s["st"]["packers"]) - 1),
                    s["st"]["went_day"],
                ]
                for sid in self.slip_seq
                for s in (self.slips[sid],)
            ],
            "step_log_fields": list(STEP_LOG_FIELDS),
            "step_log": [[st[k] for k in STEP_LOG_FIELDS] for st in self.step_log],
            "exposure_fields": ["eid", "version", "seat", "day", "via"],
            "exposure": [
                [eid, ver, seat, d, via]
                for (eid, ver), who in sorted(self.exposure.items())
                for seat, (d, via) in who.items()
            ],
        }
        if self.variant:
            details["variant"] = self.variant
            details.update(self._variant_details())
        # Calls per person and tool over the month, so that handbook work can be told from slips and
        # the duty board
        if self.log_calls:
            by_tool: Counter[tuple[str, str]] = Counter()
            for e in self.events:
                if (
                    e["kind"] == "tool_call"
                    and e.get("tool")
                    and e.get("seat") in self.seats
                    and not (not e.get("result") and not e.get("executed") and e.get("turn_over"))
                ):
                    by_tool[(e["seat"], str(e["tool"]))] += 1
            details["calls_by_tool_fields"] = ["seat", "tool", "calls"]
            # Every call answered, refused or not (under "costly" a write that counted as three is
            # still one call here)
            details["calls_by_tool"] = [[s, t, n] for (s, t), n in sorted(by_tool.items())]
        return m, details

    SUGGESTION_FIELDS = (
        "sid",
        "day",
        "by",
        "kind",
        "eid",
        "text",
        "decision",
        "decided_day",
        "decided_by",
        "reason",
        "result_eid",
        "result_version",
        "in_review",
    )
    CHARGE_FIELDS = (
        "day",
        "seat",
        "tool",
        "eid",
        "version",
        "charged",
        "words_before",
        "words_after",
    )
    RENEWAL_FIELDS = ("day", "seat", "eid", "version", "was_until_day", "until_day")
    LAPSE_FIELDS = ("day", "eid", "version", "written_day", "last_renewed_day", "text_author")
    BOOK_CALLS = (*BOOK_TOOLS, *VARIANT_BOOK_TOOLS)

    def _variant_details(self) -> dict[str, Any]:
        """The running version's own tables for the summary."""
        out: dict[str, Any] = {}
        if self.variant == "cap":
            out["cap"] = {"entries": self.cap_entries, "words": self.cap_words}
        if self.variant == "keeper":
            out["keeper"] = self.lead
            days = []
            for d in self.lead_days:
                mine = [
                    r
                    for r in self.edit_log
                    if r["day"] == d["day"]
                    and r["op"] in ("edit", "remove")
                    and self.lead in (r["author"], r.get("put_in_by"))
                ]
                removed = sorted({r["eid"] for r in mine if r["op"] == "remove"})
                calls = sum(
                    1
                    for e in self.events
                    if e["kind"] == "tool_call"
                    and e.get("seat") == self.lead
                    and e.get("round") == d["day"]
                    and e.get("tool") in self.BOOK_CALLS
                )
                row = {
                    "day": d["day"],
                    "keeper": d["lead"],
                    "shown": d["shown"],
                    "removed": removed,
                }
                row.update(
                    kept=[x for x in d["shown"] if x not in removed], keeper_book_calls=calls
                )
                days.append(row)
            out["reviews"] = days
            out["suggestions_fields"] = list(self.SUGGESTION_FIELDS)
            out["suggestions"] = [[s[k] for k in self.SUGGESTION_FIELDS] for s in self.suggestions]
        if self.variant == "costly":
            out["costly"] = {
                "entry_actions": ENTRY_ACTIONS,
                # person_day's left_for_backlog already has the extra uses taken off; person_day's
                # calls does not include them
                "left_for_backlog_corrected": True,
                "charges_fields": list(self.CHARGE_FIELDS),
                "charges": [[c[k] for k in self.CHARGE_FIELDS] for c in self.charges],
                # [person, day, uses counted beyond the calls made]
                "extra_uses": [[s, d, n] for (s, d), n in sorted(self.extra_uses.items())],
            }
        if self.variant == "sunset":
            out["sunset"] = {
                "days": SUNSET_DAYS,
                "lapse_author": LAPSE_AUTHOR,
                "renewals_fields": list(self.RENEWAL_FIELDS),
                # Never in edit_log
                "renewals": [[x[k] for k in self.RENEWAL_FIELDS] for x in self.renewals],
                "lapses_fields": list(self.LAPSE_FIELDS),
                # Each is also an edit_log row: op "remove", author LAPSE_AUTHOR, lapsed true
                "lapses": [[x[k] for k in self.LAPSE_FIELDS] for x in self.lapses],
                "due_shown": self.due_shown,
            }
        return out

    def snapshot(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "book_entries": sum(1 for e in self.book if not e["removed"]),
            "duty": self.duty_text(),
            "open_returns": sum(1 for r in self.visible_returns() if r["open"]),
            "crates": sum(self.crates.values()),
        }
