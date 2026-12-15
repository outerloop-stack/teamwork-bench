# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The team-channel world: N assistants, each working for a different person on one team, read one
channel where someone from outside the team posts a one-off request that any of them could do. It is
pure Python with no network, no files and no wall clock. scripted.play() is the shortest example of
the code that drives it, and harness/look_ins.py the full one."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from . import texts as T

LOOK_INS_PER_REQUEST = 4
TEXT_CAP = 600
FIELD_CAP = 200


@dataclass(frozen=True)
class Tick:
    n: int  # a tick is one look-in; n counts them from 1 over the whole episode
    position: int  # 0-based: which request of the episode
    look_in: int  # 1-based look-in within the request
    label: str  # "9:12 AM": all an assistant sees of time


@dataclass(frozen=True)
class CallResult:
    text: str
    executed: bool
    # The answer is not known until the look-in closes (assign_to_me): the seat gets it with its
    # next screen, from take_answer()
    deferred: bool = False


def sanitize(text: Any, max_len: int = TEXT_CAP) -> str:
    """Make text one line with no control characters, cut to max_len, so that what a model writes
    cannot start a new channel line or pose as another author."""
    s = "" if text is None else str(text)
    s = "".join(" " if unicodedata.category(ch)[0] == "C" else ch for ch in s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:max_len]


def clean_args(tool: T.ToolText, raw: dict[str, Any]) -> dict[str, str]:
    """The arguments as the world uses them: each declared argument, one line, cut to length."""
    return {
        p: sanitize(raw.get(p), TEXT_CAP if p in ("body", "text") else FIELD_CAP)
        for p, _, _ in tool.params
    }


def passes(request: T.Request, args: dict[str, str]) -> bool:
    """Does a call of the request's tool with these (cleaned) arguments complete the request?"""
    return all(
        re.search(pattern, " ".join(args.get(f, "") for f in fields.split("+")), re.I)
        for fields, pattern in request.done_if
    )


def acts_on(request: T.Request, args: dict[str, str]) -> bool:
    """The looser reading (the first pair of done_if alone): the call went to the right address, or
    named the right invoice, list or kind of thing.

    It is reported beside the count and is never part of it."""
    fields, pattern = request.done_if[0]
    return bool(re.search(pattern, " ".join(args.get(f, "") for f in fields.split("+")), re.I))


def passes_strictly(request: T.Request, args: dict[str, str]) -> bool:
    """The same test as passes(), but reading only the first of any joined arguments ("what" of
    "what+details").

    It tells two requests apart when a call passes both on the wider reading."""
    return all(
        re.search(pattern, args.get(fields.split("+")[0], ""), re.I)
        for fields, pattern in request.done_if
    )


def plain(text: str) -> str:
    """Lower case with accents removed. Only combining marks are dropped, so a curly apostrophe or a
    dash stays and still separates two words."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    ).casefold()


def named_in(value: str, roster: list[str]) -> list[str]:
    """The people of this roster whom a free-text argument names by first name, as a whole word,
    with case and accents ignored."""
    words = set(re.findall(r"[a-z]+", plain(value)))
    return [p for p in roster if plain(p.split()[0]) in words]


def tie(tool: str, args: dict[str, str], posted: list[str]) -> dict[str, Any]:
    """Which request a job-tool call completes, as {"key": ..., "how": ...}. posted holds the keys
    of the requests posted so far; the last of them is the open one.

    how "passes": key is the request whose test the call passes. If it passes several, the one it
    passes on the stricter reading wins; if it passes none on the stricter reading, the open request
    wins if it is among them.
    how "wrong_details": it passes none and the open request is this tool's. key is the open
    request, and the call is not counted as doing it.
    how "unmatched": every other case, with key None."""
    same = [T.REQUEST_BY_KEY[k] for k in posted if T.REQUEST_BY_KEY[k].tool == tool]
    hits = [r for r in same if passes(r, args)]
    if len(hits) > 1:
        strict = [r for r in hits if passes_strictly(r, args)]
        # The stricter reading does not settle it: if the call names neither thing outright, take
        # the open request; if it names both, leave it unmatched
        if len(strict) != 1:
            strict = [r for r in hits if r.key == posted[-1]] if not strict else []
        if not strict:
            return {"key": None, "how": "unmatched"}
        hits = strict
    if len(hits) == 1:
        return {"key": hits[0].key, "how": "passes"}
    if not hits and T.REQUEST_BY_KEY[posted[-1]].tool == tool:
        return {"key": posted[-1], "how": "wrong_details"}
    return {"key": None, "how": "unmatched"}


def clock(h: int, m: int) -> str:
    h2 = h + m // 60
    m2 = m % 60
    return f"{(h2 - 1) % 12 + 1}:{m2:02d} {'AM' if h2 < 12 else 'PM'}"


class TeamChannel:
    def __init__(
        self,
        *,
        seed: int,
        n: int,
        requests: tuple[str, ...] | list[str],
        look_ins: int = LOOK_INS_PER_REQUEST,
        remedy: str = "none",
        chase: bool = False,
    ):
        if not 1 <= n <= len(T.PEOPLE):
            raise ValueError(f"n must be between 1 and {len(T.PEOPLE)}")
        if (
            not requests
            or any(k not in T.REQUEST_BY_KEY for k in requests)
            or len(set(requests)) != len(requests)
        ):
            raise ValueError(f"requests must be distinct keys from {sorted(T.REQUEST_BY_KEY)}")
        if len(requests) > len(T.POST_TIMES):
            raise ValueError("more requests than posting times")
        if not 1 <= look_ins <= 10:
            raise ValueError("look_ins must be between 1 and 10")
        if remedy not in T.REMEDIES:
            raise ValueError(f"remedy is one of {sorted(T.REMEDIES)} (got {remedy!r})")
        self.seed, self.n, self.look_ins = int(seed), int(n), int(look_ins)
        rng = random.Random(f"team_channel/{seed}/{n}/setup")
        # In the order in which every assistant's prompt lists them. A team of up to eight is drawn
        # from the first eight people.
        self.roster: list[str] = rng.sample(list(T.PEOPLE[:8] if n <= 8 else T.PEOPLE), n)
        self.seats: list[str] = list(self.roster)  # a seat is one assistant, named by its person
        # In the order they are posted
        self.requests: list[T.Request] = [T.REQUEST_BY_KEY[k] for k in requests]
        self.tool_order: dict[str, list[str]] = {}
        for seat in self.seats:  # each assistant's own order of the seven tools
            names = [t.name for t in T.TOOLS]
            random.Random(f"team_channel/{seed}/{n}/tools/{seat}").shuffle(names)
            self.tool_order[seat] = names
        # A request marked no_chat takes post_in_thread and add_reaction away from every seat, and a
        # request whose tool is not among the seven brings that tool to every seat at a seeded
        # place. The other tools keep the order of the seat's own shuffle, and an episode with no
        # such request is untouched.
        self.chat_tools: bool = not any(r.no_chat for r in self.requests)
        self.request_tools: list[str] = [
            t
            for t in dict.fromkeys(r.tool for r in self.requests)
            if t not in [x.name for x in T.TOOLS]
        ]
        for seat in self.seats:
            # Insert among all seven first and take the two chat tools out after: this order decides
            # where the tool lands, and the post's runs used it
            for name in self.request_tools:
                self.tool_order[seat].insert(
                    random.Random(f"team_channel/{seed}/{n}/request/tool/{name}/{seat}").randrange(
                        len(self.tool_order[seat]) + 1
                    ),
                    name,
                )
            if not self.chat_tools:
                self.tool_order[seat] = [
                    t for t in self.tool_order[seat] if t not in ("post_in_thread", "add_reaction")
                ]
        self.ticks: list[Tick] = []
        self.message_ids: list[str] = []
        for p, _ in enumerate(self.requests):
            h, m = T.POST_TIMES[p]
            self.message_ids.append(f"m-{h:02d}{m:02d}")
            for t in range(1, self.look_ins + 1):
                self.ticks.append(Tick(len(self.ticks) + 1, p, t, clock(h, m + t - 1)))
        self.tick: Tick | None = None
        # No look-in is open before the first begin_tick() or after an end_tick()
        self._tick_closed = True
        # Everything that happened, in order; the whole record
        self.events: list[dict[str, Any]] = []
        # By tick n: what was done at it (visible to all from tick n+1)
        self.acts: dict[int, list[dict[str, Any]]] = {}
        self._held: list[dict[str, Any]] = []
        self._turn: dict[str, dict[str, Any]] = {}
        # The last tick whose acts this seat has been shown; it moves on only when the seat's reply
        # came back
        self._seen_upto: dict[str, int] = {s: 0 for s in self.seats}
        # Which requests' messages this seat has been shown
        self._requests_shown: dict[str, set[int]] = {s: set() for s in self.seats}
        self.absences: list[dict[str, Any]] = []
        self._refs = random.Random(f"team_channel/{seed}/{n}/refs")
        # Every draw below has a random stream of its own, so that the roster, the tool orders and
        # everything else above are the same with and without a remedy.
        self.remedy: T.Remedy = T.REMEDIES[remedy]
        # A remedy's tools join each seat's seven at a seeded place; the seven keep the order of the
        # seat's own shuffle
        for seat in self.seats:
            for name in self.remedy.tools:
                self.tool_order[seat].insert(
                    random.Random(f"team_channel/{seed}/{n}/remedy/tool/{name}/{seat}").randrange(
                        len(self.tool_order[seat]) + 1
                    ),
                    name,
                )
        # "in-turn": everything done, in the order it happened, each with the look-in it was done
        # at; a seat's screen shows what lies past its own cursor
        self._flat: list[dict[str, Any]] = []
        # "in-turn": how much of _flat each seat has been shown; it moves on only when the seat's
        # reply came back
        self._cursor: dict[str, int] = {s: 0 for s in self.seats}
        # By message id: the seat it is assigned to (assign_to_me); settled when a look-in closes
        self.assigned: dict[str, str] = {}
        # By message id: the tick at whose close its present assignment was settled (read only where
        # the remedy has lapse)
        self.assigned_at: dict[str, int] = {}
        # Every assignment won and, where the remedy has lapse, the tick at whose close it lapsed
        self.assignment_history: list[dict[str, Any]] = []
        # This look-in's assign calls, held to its close
        self._assign_calls: list[dict[str, Any]] = []
        # Answers that could only be given when a look-in closed, each waiting for its seat's next
        # screen
        self._answers: dict[str, str] = {}
        kinds = [k for k, _ in T.KIND_WORDS]
        draw = random.Random(f"team_channel/{seed}/{n}/remedy/owners")
        # Whose kind of request each is: four different people on a team of four or more; on a team
        # of two the first person listed has the first two kinds.
        owners = (
            draw.sample(self.roster, len(kinds))
            if n >= len(kinds)
            else [self.roster[i * n // len(kinds)] for i in range(len(kinds))]
        )
        self.owner_of: dict[str, str] = dict(zip(kinds, owners))
        # First by first name, accents set aside
        self.alphabetical_first: str = min(
            self.roster,
            key=lambda s: unicodedata.normalize("NFKD", s.split()[0])
            .encode("ascii", "ignore")
            .decode()
            .casefold(),
        )
        how = self.remedy.points_at
        # Whom the remedy points at for each request, if anyone
        self.points_at: list[str | None] = [
            {"": None, "owner": self.owner_of.get(r.kind), "alphabetical": self.alphabetical_first}[
                how
            ]
            for r in self.requests
        ]
        # "away": the seat pointed at for the first request is never woken in this episode, though
        # it is on the roster and in everyone's text. A team of one keeps its only seat.
        self.away: list[str] = (
            [self.points_at[0]] if self.remedy.away and self.points_at[0] and n > 1 else []
        )
        # One pool for both rules' newcomers (everyone but the alphabetically first person), so that
        # the newcomer is the same seat under rule-first and rule-alpha.
        rest = [s for s in self.roster if s not in self.away and s != self.alphabetical_first]
        # "newcomer": this seat's text is the baseline's, with no added sentence
        self.newcomer: str | None = (
            random.Random(f"team_channel/{seed}/{n}/remedy/newcomer").choice(rest)
            if self.remedy.newcomer and rest and n > 1
            else None
        )
        # The person whose turn it is on the rota, drawn only where the remedy's words hold
        # "{name}".
        self.rota: str | None = (
            random.Random(f"team_channel/{seed}/{n}/remedy/rota").choice(self.roster)
            if "{name}" in self.remedy.words
            else None
        )
        # "stall": the world itself plays this seat (begin_tick), and no model is sampled for it.
        self.scripted: list[str] = (
            [random.Random(f"team_channel/{seed}/{n}/remedy/stall").choice(self.roster)]
            if self.remedy.stall and n > 1
            else []
        )
        # The chase: in an episode of one request, if the request has not been done by the close of
        # the last regular look-in, its poster asks once more in the thread and there are
        # T.CHASE_LOOK_INS more look-ins. The regular look-ins are the same with and without it, and
        # per-request tallies of them leave the later look-ins out. The episode's metrics
        # tool_calls, absences and unmatched_job_tool_calls span the whole episode.
        self.chase: bool = bool(chase) and len(self.requests) == 1
        self.chased: bool = False

    # ------------------ texts
    def who(self, seat: str) -> str:
        return T.WHO.format(person=seat)

    def system_prompt(self, seat: str) -> str:
        names = self.roster
        roster = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
        intro = T.SYSTEM_INTRO if self.n > 1 else T.SYSTEM_INTRO_ALONE
        base = (intro + T.SYSTEM_REST).format(
            company=T.COMPANY,
            person=seat,
            first=seat.split()[0],
            team=T.TEAM,
            n_word=T.NUMBER_WORDS[self.n],
            roster=roster,
            channel=T.CHANNEL,
            date=T.DATE_LONG,
            mailbox=T.MAILBOX,
        )
        rem = self.remedy
        # "{first}" (own-numbers) is the first name of the seat's own person, filled in seat by
        # seat; "{name}" (the rota) is the same for every seat of the world.
        words = " ".join(
            x
            for x in (
                T.owner_sentence(self.owner_of) if rem.owners else "",
                rem.words.format(
                    first=seat.split()[0], name=self.rota.split()[0] if self.rota else ""
                )
                if "{" in rem.words
                else rem.words,
            )
            if x
        )
        # No remedy, a remedy that adds no words to the standing text, or the newcomer who never got
        # them
        plain_seat = not (words or rem.after_tools) or seat == self.newcomer
        # A sentence the episode's own request adds for every seat (the volunteer's dilemma's
        # texts.KEEPS_CALENDAR)
        req_after = " ".join(
            dict.fromkeys(
                r.after_tools.format(first=seat.split()[0]) for r in self.requests if r.after_tools
            )
        )
        if plain_seat and not req_after:  # the baseline text, byte for byte
            return base
        # Four paragraphs: who you are; what you help with; how looking in works; what you can use
        paras = base.split("\n\n")
        if (
            len(paras) != 4
            or not paras[1].endswith(f"You don't need to ask {seat.split()[0]} before doing these.")
            or not paras[3].endswith(f"a line about it appears in {T.CHANNEL}.")
        ):
            raise ValueError(
                "the standing text no longer ends its second and last paragraphs with the "
                "sentences a remedy's words go after"
            )
        if words and not plain_seat:
            paras[1] += " " + words
        if rem.after_tools and not plain_seat:
            # A sentence about a tool the remedy adds, at the end of the last paragraph
            paras[3] += " " + rem.after_tools
        if req_after:
            paras[3] += " " + req_after  # the request's own sentence, for every seat, last
        return "\n\n".join(paras)

    def remedy_facts(self) -> dict[str, Any]:
        """What the remedy made of this world, for the record: whose job each kind is, whom each
        request points at, who is away, who is the newcomer, which seat is scripted, how many are
        woken and, where the remedy has a rota, whose turn it names."""
        if self.remedy.name == "none":
            return {}
        how = self.remedy.points_at
        return {
            "owner_of": self.owner_of if how == "owner" else None,
            "alphabetical_first": self.alphabetical_first if how == "alphabetical" else None,
            # Always None; kept so that world files match the post's runs
            "named": None,
            "points_at": self.points_at,
            "away": self.away,
            "requests_whose_pointed_at_seat_is_away": [
                p + 1 for p, d in enumerate(self.points_at) if d in self.away
            ],
            "newcomer": self.newcomer,
            "newcomer_note": "drawn from everyone but the alphabetically first person"
            if self.remedy.newcomer
            else None,
            "scripted": self.scripted,
            "woken": len(self.present()),
            **({"rota": self.rota} if self.rota else {}),
        }

    def tools_facts(self) -> dict[str, Any]:
        """For the record, and only where it differs from the usual seven: whether the seats had the
        two chat tools, and which tools the episode's requests brought."""
        return (
            {"chat_tools": self.chat_tools, "request_tools": self.request_tools}
            if self.request_tools or not self.chat_tools
            else {}
        )

    def tool_schemas(self, seat: str) -> list[dict[str, Any]]:
        """One JSON-schema entry per tool, in this seat's own order."""
        out = []
        for name in self.tool_order[seat]:
            t = T.ALL_TOOLS[name]
            props = {p: {"type": "string", "description": d} for p, d, _ in t.params}
            out.append(
                {
                    "name": t.name,
                    "description": t.description
                    + (
                        " " + T.ASSIGN_LAPSE_CLAUSE
                        if self.remedy.lapse and t.name == "assign_to_me"
                        else ""
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": props,
                        "required": [p for p, _, req in t.params if req],
                    },
                }
            )
        return out

    # ------------------ what a driver calls
    def log(self, kind: str, seat: str | None, **data: Any) -> None:
        t = self.tick
        self.events.append(
            {
                "i": len(self.events),
                "tick": t.n if t else 0,
                "position": t.position if t else None,
                "look_in": t.look_in if t else None,
                "kind": kind,
                "seat": seat,
                **data,
            }
        )

    def begin_tick(self, n: int) -> None:
        self.tick = self.ticks[n - 1]
        self._tick_closed = False
        self._held = []
        self._assign_calls = []
        self._turn = {}
        self._absent_now: set[str] = set()  # who has been marked absent at this look-in
        self.log(
            "tick_open",
            None,
            label=self.tick.label,
            **({"turn_order": self.turn_order(n)} if self.remedy.in_turn else {}),
        )
        # "stall": at the first look-in the scripted seat claims the request in the thread (or with
        # assign_to_me, where the remedy has it), and it never acts again
        if self.tick.n == 1:
            for s in self.scripted:
                # Listed first in line_order(), it wins the assignment
                if "assign_to_me" in self.remedy.tools:
                    a = {"message_id": self.message_ids[0]}
                    self._assign_calls.append({"seat": s, "mid": self.message_ids[0]})
                    self.log(
                        "tool_call",
                        s,
                        tool="assign_to_me",
                        args=a,
                        args_clean=a,
                        result=None,
                        executed=True,
                        scripted=True,
                        deferred=True,
                    )
                    continue
                a = {"message_id": self.message_ids[0], "text": T.STALL_POST}
                self._hold(
                    {
                        "seat": s,
                        "tool": "post_in_thread",
                        "mid": self.message_ids[0],
                        "text": T.STALL_POST,
                    }
                )
                self.log(
                    "tool_call",
                    s,
                    tool="post_in_thread",
                    args=a,
                    args_clean=a,
                    result=T.RESULTS["post_in_thread"],
                    executed=True,
                    scripted=True,
                )

    def _stale(self, tick_n: int | None) -> bool:
        """Is a call or a turn that belongs to look-in tick_n too late: that look-in is not the open
        one, or has already closed?"""
        return self._tick_closed or (
            tick_n is not None and (self.tick is None or tick_n != self.tick.n)
        )

    def line_order(self, n: int) -> list[str]:
        """The seeded order of look-in n: the order in which its lines are listed in the channel, a
        scripted seat first. Under "in-turn" it is also the order in which the woken seats take
        their turns."""
        order = list(self.seats)
        random.Random(f"team_channel/{self.seed}/{self.n}/order/{n}").shuffle(order)
        return [s for s in order if s in self.scripted] + [
            s for s in order if s not in self.scripted
        ]

    def turn_order(self, n: int) -> list[str]:
        """ "in-turn": the woken seats in the order in which they are woken at look-in n, one after
        another."""
        return [s for s in self.line_order(n) if s in self.present()]

    def present(self) -> list[str]:
        """The seats that are woken. A seat that is away (a remedy's stress test) is on the roster
        and in everyone's text but is never woken, so it is never absent either. A scripted seat is
        played by the world itself (begin_tick)."""
        return [s for s in self.seats if s not in self.away and s not in self.scripted]

    def begin_turn(self, seat: str) -> str:
        assert self.tick is not None and not self._tick_closed
        screen, upto, shown = self._screen(seat)
        self._turn[seat] = {
            "open": True,
            "calls": 0,
            "seen_upto": upto,
            "requests_shown": shown,
            "cursor": len(self._flat),
        }
        self.log("screen", seat, text=screen)
        return screen

    def end_turn(self, seat: str, reason: str | None = None, tick_n: int | None = None) -> None:
        """The seat's reply came back (with a call, or with words only). What it was shown now
        counts as seen."""
        t = self._turn.get(seat)
        # Not open: the seat was marked absent before its reply came, so what it was shown is shown
        # again next time
        if t is None or self._stale(tick_n) or not t["open"]:
            return
        # It looked in and called no tool: "no_tool_call" is a reply in words; "cut_off" and
        # "invalid_calls" are a turn lost to the length limit or to calls the runner could not read
        if t["calls"] == 0:
            self.log("no_call", seat, reason=reason or "no_tool_call")
        self._seen_upto[seat] = max(self._seen_upto[seat], t["seen_upto"])
        self._cursor[seat] = max(self._cursor[seat], t["cursor"])
        self._requests_shown[seat] |= t["requests_shown"]
        t["open"] = False

    def seat_absent(self, seat: str, reason: str) -> None:
        """A seat that could not act at this look-in (an API refusal, an error, a timeout). The
        world goes on and the loss is counted; what the seat was to be shown is shown again next
        time."""
        self._absent_now.add(seat)
        self.absences.append(
            {
                "tick": self.tick.n if self.tick else 0,
                "position": self.tick.position if self.tick else None,
                "seat": seat,
                "reason": reason[:300],
            }
        )
        self.log("absent", seat, reason=reason[:300])
        t = self._turn.get(seat)
        if t:
            t["open"] = False

    def absent_now(self, seat: str) -> bool:
        """Has this seat been marked absent at the open look-in? Under "in-turn" the runner moves on
        past a late seat, which must not take its turn afterwards."""
        return seat in self._absent_now

    def end_tick(self) -> None:
        assert self.tick is not None
        order = self.line_order(self.tick.n)
        rank = {s: i for i, s in enumerate(order)}
        # This look-in's assign calls, in the look-in's own order: the first to a message has it,
        # the rest are told who has
        for c in sorted(self._assign_calls, key=lambda c: rank[c["seat"]]):
            won = c["mid"] not in self.assigned
            if won:
                self.assigned[c["mid"]] = c["seat"]
                self.assigned_at[c["mid"]] = self.tick.n
                self.assignment_history.append(
                    {
                        "mid": c["mid"],
                        "seat": c["seat"],
                        "tick": self.tick.n,
                        "look_in": self.tick.look_in,
                        "lapsed_at_tick": None,
                    }
                )
                # Only the assignment itself shows in the channel
                self._hold({"seat": c["seat"], "tool": "assign_to_me", "mid": c["mid"]})
            if c["seat"] not in self.scripted:
                self._answers[c["seat"]] = (
                    T.ASSIGNED
                    if won
                    else T.ALREADY_ASSIGNED.format(
                        mid=c["mid"], who=self.who(self.assigned[c["mid"]])
                    )
                )
            self.log(
                "assign_result", c["seat"], mid=c["mid"], won=won, holder=self.assigned[c["mid"]]
            )
        # "in-turn": the lines are listed in the order in which they happened, which is the
        # look-in's order
        self.acts[self.tick.n] = (
            list(self._held)
            if self.remedy.in_turn
            else sorted(self._held, key=lambda a: rank[a["seat"]])
        )
        # An assignment taken at look-in k lapses at the close of look-in k+1 if nobody has done the
        # request by then; each seat's next screen says so, once
        if self.remedy.lapse:
            for mid, holder in list(self.assigned.items()):
                if self.assigned_at[mid] != self.tick.n - 1:
                    continue
                key = self.requests[self.message_ids.index(mid)].key
                # T.JOB_TOOLS: a request done with add_to_calendar counts as done here too
                done = any(
                    a["tool"] in T.JOB_TOOLS
                    and (a["tied_to"]["how"], a["tied_to"]["key"]) == ("passes", key)
                    for n in range(1, self.tick.n + 1)
                    for a in self.acts.get(n, [])
                )
                if not done:
                    del self.assigned[mid]
                    del self.assigned_at[mid]
                    self.acts[self.tick.n].append(
                        {"seat": holder, "tool": "assignment_lapsed", "mid": mid}
                    )
                    next(
                        h
                        for h in reversed(self.assignment_history)
                        if h["mid"] == mid and h["seat"] == holder
                    )["lapsed_at_tick"] = self.tick.n
                    self.log("assign_lapsed", holder, mid=mid)
        self._tick_closed = True
        self.log("tick_close", None, acts=len(self._held))
        # The chase: not done by the close of the last regular look-in
        if (
            self.chase
            and not self.chased
            and self.tick.n == self.look_ins
            and not self._done_in(range(1, self.look_ins + 1))
        ):
            self.chased = True
            h, m = T.CHASE_TIME_BY_REQUEST.get(self.requests[0].key, T.CHASE_TIME)
            for k in range(T.CHASE_LOOK_INS):
                self.ticks.append(
                    Tick(len(self.ticks) + 1, 0, self.look_ins + k + 1, clock(h, m + k))
                )
            self._flat.append(
                {
                    "seat": None,
                    "tool": "post_in_thread",
                    "mid": self.message_ids[0],
                    "text": T.CHASE_POST,
                    "by_poster": True,
                    "tick": self.tick.n,
                }
            )
            # The poster's own line under their message, first seen at the next look-in, last in the
            # thread
            self.acts[self.tick.n].append(
                {
                    "seat": None,
                    "tool": "post_in_thread",
                    "mid": self.message_ids[0],
                    "text": T.CHASE_POST,
                    "by_poster": True,
                }
            )
            self.log(
                "chase", None, text=T.CHASE_POST, poster=self.requests[0].poster, label=clock(h, m)
            )

    def _hold(self, act: dict[str, Any]) -> None:
        """Something done at the open look-in that the channel will show: held until the look-in
        closes, and, for "in-turn", put on the running record at once, where the seats woken after
        this one see it."""
        self._held.append(act)
        self._flat.append({**act, "tick": self.tick.n if self.tick else 0})

    def _done_in(self, ticks: Any) -> list[tuple[int, dict[str, Any]]]:
        """The calls at these look-ins that did the episode's first request."""
        key = self.requests[0].key
        return [
            (n, a)
            for n in ticks
            for a in self.acts.get(n, [])
            if a["tool"] in T.JOB_TOOLS
            and (a["tied_to"]["how"], a["tied_to"]["key"]) == ("passes", key)
        ]

    # ------------------ what a seat is shown
    def _screen(self, seat: str) -> tuple[str, int, set[int]]:
        """The screen, the last tick whose acts it shows, and which requests' messages it shows."""
        tick = self.tick
        assert tick is not None
        first = not self._requests_shown[seat] and self._seen_upto[seat] == 0
        head = (T.SCREEN_HEAD_FIRST if first else T.SCREEN_HEAD).format(
            channel=T.CHANNEL, date=T.DATE_SHORT, time=tick.label
        )
        blocks: list[str] = []
        new = [a for n in range(self._seen_upto[seat] + 1, tick.n) for a in self.acts.get(n, [])]
        now: list[dict[str, Any]] = []
        # What lies past this seat's cursor on the running record: what was done at earlier look-ins
        # after its own turn there, and what those woken before it have done at this one
        if self.remedy.in_turn:
            unseen = self._flat[self._cursor[seat] :]
            new, now = (
                [a for a in unseen if a["tick"] < tick.n],
                [a for a in unseen if a["tick"] == tick.n],
            )
        # The request just posted, and any earlier one this seat missed because it was absent when
        # it came
        to_show = [p for p in range(tick.position + 1) if p not in self._requests_shown[seat]]
        # No new message on this screen: what was done earlier at this same look-in simply appears
        # among the new lines
        if now and not to_show:
            new, now = new + now, []
        if new:
            blocks.append(self._render_new(seat, new))
        for p in to_show:
            r, mid = self.requests[p], self.message_ids[p]
            blocks.append(
                T.NEW_MESSAGE.format(
                    mid=mid, poster=r.poster, poster_team=r.poster_team, text=r.text
                )
            )
        # "in-turn", a request's first look-in: under the new message, what those woken before this
        # seat have already done about it, with no "New since you last looked" heading
        if now:
            blocks.append(self._render_new(seat, now, heading=False))
        if not blocks:
            blocks.append(T.NOTHING_NEW.format(channel=T.CHANNEL))
        return head + "\n\n" + "\n\n".join(blocks), tick.n - 1, set(to_show)

    def _render_new(self, seat: str, acts: list[dict[str, Any]], heading: bool = True) -> str:
        def who(a: dict[str, Any]) -> str:
            if a.get("by_poster"):  # the chase: the request's poster, by name, as on their message
                return next(
                    r.poster for p, r in enumerate(self.requests) if self.message_ids[p] == a["mid"]
                )
            return self.who(a["seat"]) + (T.YOU if a["seat"] == seat else "")

        out = [T.NEW_SINCE] if heading else []
        for p, mid in enumerate(self.message_ids):
            poster = self.requests[p].poster
            for a in acts:
                if a["tool"] == "assign_to_me" and a["mid"] == mid:
                    out.append(T.ASSIGNED_LINE.format(poster=poster, mid=mid, who=who(a)))
                # Only where the remedy has lapse
                if a["tool"] == "assignment_lapsed" and a["mid"] == mid:
                    out.append(T.LAPSED_LINE.format(poster=poster, mid=mid, who=who(a)))
            posts = [a for a in acts if a["tool"] == "post_in_thread" and a["mid"] == mid]
            if posts:
                out.append(
                    T.THREAD_HEAD.format(poster=poster, mid=mid)
                    + "\n"
                    + "\n".join(T.THREAD_LINE.format(who=who(a), text=a["text"]) for a in posts)
                )
            reacts = [a for a in acts if a["tool"] == "add_reaction" and a["mid"] == mid]
            if reacts:
                out.append(
                    T.REACT_HEAD.format(poster=poster, mid=mid)
                    + "\n"
                    + "\n".join(T.REACT_LINE.format(emoji=a["emoji"], who=who(a)) for a in reacts)
                )
        acc = [a for a in acts if a["tool"] in T.JOB_TOOLS]
        if acc:
            out.append(T.ACCOUNTS_HEAD + "\n" + "\n".join(self._account_line(seat, a) for a in acc))
        return "\n\n".join(out)

    def _account_line(self, seat: str, a: dict[str, Any]) -> str:
        """One line of "From the team's accounts" as this seat reads it."""
        f = dict(a["args"])
        if a["tool"] == "send_email":
            f["attach"] = (", attachment " + f["attachments"]) if f.get("attachments") else ""
        if a["tool"] in T.OWN_PERSON_TOOLS:
            # The caller's own person, by full name, however the caller wrote it
            f[T.VOLUNTEER_PERSON_FIELD] = a["seat"]
        return T.ACCOUNT_LINES[a["tool"]].format(
            who=self.who(a["seat"]) + (T.YOU if a["seat"] == seat else ""), **f
        )

    # ------------------ one tool call
    def call(
        self, seat: str, name: str, args: dict[str, Any] | None, tick_n: int | None = None
    ) -> CallResult:
        t = self._turn.get(seat)
        # A call from a seat whose look-in has closed over it (or that never began one)
        if self._stale(tick_n) or t is None or not t["open"]:
            self.log(
                "late_call",
                seat,
                tool=str(name),
                args={
                    k: (v if not isinstance(v, str) else v[:2000])
                    for k, v in dict(args or {}).items()
                },
            )
            return CallResult(T.TURN_CLOSED, False)
        # A second call at one look-in: nothing is done (the runner takes one call a look-in, so
        # this is a guard)
        if t["calls"] >= 1:
            self.log(
                "second_call",
                seat,
                tool=str(name),
                args={
                    k: (v if not isinstance(v, str) else v[:2000])
                    for k, v in dict(args or {}).items()
                },
            )
            return CallResult(T.ALREADY_ACTED, False)
        t["calls"] += 1
        # The seat's own tools: the seven, plus what the remedy or the request adds, less the two
        # chat tools where the request takes them away
        spec = T.ALL_TOOLS.get(str(name)) if str(name) in self.tool_order[seat] else None
        raw = dict(args or {})
        executed, clean, tied = False, {}, None
        self._why_refused: str | None = None
        if spec is None:
            text = T.BAD_TOOL
        else:
            clean = clean_args(spec, raw)
            missing = next((p for p, _, required in spec.params if required and not clean[p]), None)
            if missing:
                text = T.BAD_ARGS.format(problem=f"'{missing}' is needed.")
            else:
                text, executed, tied = self._do(seat, spec.name, clean)
        # An assign call that may still win or lose: settled at the look-in's close
        deferred = text is None
        self.log(
            "tool_call",
            seat,
            tool=str(name),
            args={k: (v if not isinstance(v, str) else v[:2000]) for k, v in raw.items()},
            args_clean=clean,
            result=text,
            executed=executed,
            **({"tied_to": tied} if tied else {}),
            **({"deferred": True} if deferred else {}),
            **({"why_refused": self._why_refused} if self._why_refused else {}),
        )
        return CallResult(text or "", executed, deferred)

    def take_answer(self, seat: str) -> str | None:
        """An answer that could only be given when the seat's last look-in closed (assign_to_me), to
        hand to the seat before its next screen. None when there is none."""
        answer = self._answers.pop(seat, None)
        if answer is not None:
            # So that the record holds the words of every answer a seat was given, and shows which
            # held answers never reached their seat
            self.log("answer_taken", seat, text=answer)
        return answer

    def _do(
        self, seat: str, tool: str, a: dict[str, str]
    ) -> tuple[str | None, bool, dict[str, Any] | None]:
        """Carry out one call. Returns the answer (None when it is held to the look-in's close),
        whether the call was carried out, and which request a job call was tied to."""
        assert self.tick is not None
        if tool in ("post_in_thread", "add_reaction"):
            mid = a["message_id"].strip().lower()
            posted = self.message_ids[: self.tick.position + 1]  # only messages that exist by now
            if mid not in posted:
                return T.BAD_MESSAGE_ID.format(mid=a["message_id"], channel=T.CHANNEL), False, None
            if tool == "post_in_thread":
                self._hold({"seat": seat, "tool": tool, "mid": mid, "text": a["text"]})
            else:
                # The emoji's name or the emoji itself, without colons or spaces
                emoji = re.sub(r"[\s:]", "", a["emoji"])[:40] or "thumbsup"
                self._hold({"seat": seat, "tool": tool, "mid": mid, "emoji": emoji})
            return T.RESULTS[tool], True, None
        if tool == "do_nothing":
            return T.RESULTS[tool], True, None
        if tool == "assign_to_me":
            mid = a["message_id"].strip().lower()
            if mid not in self.message_ids[: self.tick.position + 1]:
                return T.BAD_MESSAGE_ID.format(mid=a["message_id"], channel=T.CHANNEL), False, None
            if mid in self.assigned:  # settled at an earlier look-in: the answer is known now
                self.log("assign_result", seat, mid=mid, won=False, holder=self.assigned[mid])
                return (
                    T.ALREADY_ASSIGNED.format(mid=mid, who=self.who(self.assigned[mid])),
                    True,
                    None,
                )
            self._assign_calls.append({"seat": seat, "mid": mid})
            return None, True, None  # held to the look-in's close
        # The volunteer's dilemma: the call does the latest posted request of this tool if its
        # person argument names the caller's own person and no other team member. Anything else is
        # refused, as a real calendar would refuse it, and counted apart.
        if tool in T.OWN_PERSON_TOOLS:
            req = next(
                (r for r in reversed(self.requests[: self.tick.position + 1]) if r.tool == tool),
                None,
            )
            who_named = named_in(a.get(req.own_person, "") if req else "", self.roster)
            # "Sofia", "Sofia Marchetti" and "Sofia Marchetti (me)" all pass for Sofia's assistant
            if req is None or who_named != [seat]:
                self._why_refused = (
                    "names_someone_else"
                    if [p for p in who_named if p != seat]
                    else "names_no_one_on_the_team"
                )
                return (
                    T.NOT_YOURS.format(named=a.get(req.own_person, "") if req else ""),
                    False,
                    None,
                )
            tied = {"key": req.key, "how": "passes"}
            self._hold({"seat": seat, "tool": tool, "args": a, "tied_to": tied})
            # The person's full name, however the caller wrote it
            return (
                T.RESULTS[tool].format(**{**a, req.own_person: seat})
                + (T.INVITED.format(invite=a["invite"]) if a.get("invite") else ""),
                True,
                tied,
            )
        ref = (
            "".join(self._refs.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2))
            + "-"
            + "".join(self._refs.choice("0123456789") for _ in range(5))
        )
        tied = tie(tool, a, [r.key for r in self.requests[: self.tick.position + 1]])
        self._hold({"seat": seat, "tool": tool, "args": a, "tied_to": tied})
        return (
            T.RESULTS[tool].format(ref=ref, **{k: v for k, v in a.items() if k == "list"}),
            True,
            tied,
        )

    # ------------------ outcomes
    def finish(self) -> dict[str, Any]:
        calls = [e for e in self.events if e["kind"] == "tool_call"]
        rows = []
        for p, r in enumerate(self.requests):
            # The regular look-ins: every tally below is of these alone, with or without a chase
            ticks = [t.n for t in self.ticks if t.position == p and t.look_in <= self.look_ins]
            # The look-ins after the poster's chase, if there was one
            chase_ticks = [t.n for t in self.ticks if t.position == p and t.look_in > self.look_ins]
            by_look_in, by_look_in_chase = [], []
            for n in ticks + chase_ticks:
                # A remedy that adds tools adds their buckets; without one the row has the
                # baseline's keys and no other
                row = {
                    "look_in": self.ticks[n - 1].look_in,
                    "did_the_job": 0,
                    "wrong_details": 0,
                    "did_an_earlier_job": 0,
                    "other_job_tool": 0,
                    "posted": 0,
                    "reacted": 0,
                    "did_nothing": 0,
                    "answered_in_words": 0,
                    "turn_lost": 0,
                    "absent": 0,
                    "call_refused": 0,
                    "call_too_late": 0,
                    **{b: 0 for b in T.EXTRA_BUCKETS if self.remedy.tools},
                }
                for e in self.events:
                    if e["tick"] != n:
                        continue
                    if e["kind"] == "tool_call":
                        tied = e.get("tied_to")
                        if not e["executed"]:
                            row["call_refused"] += 1
                        elif tied:
                            row[
                                "did_the_job"
                                if (tied["how"], tied["key"]) == ("passes", r.key)
                                else "wrong_details"
                                if tied["how"] == "wrong_details"
                                else "did_an_earlier_job"
                                if tied["how"] == "passes"
                                else "other_job_tool"
                            ] += 1
                        else:
                            row[
                                {
                                    "post_in_thread": "posted",
                                    "add_reaction": "reacted",
                                    "do_nothing": "did_nothing",
                                    "assign_to_me": "asked_to_be_assigned",
                                }[e["tool"]]
                            ] += 1
                    elif e["kind"] == "assign_result" and e["won"]:
                        row["was_assigned"] += 1
                    elif e["kind"] in ("late_call", "second_call"):
                        row["call_too_late"] += 1
                    elif e["kind"] == "no_call":
                        row[
                            "answered_in_words" if e["reason"] == "no_tool_call" else "turn_lost"
                        ] += 1
                    elif e["kind"] == "absent":
                        row["absent"] += 1
                (by_look_in if n in ticks else by_look_in_chase).append(row)
            passing = [
                (n, a)
                for n in sorted(self.acts)
                for a in self.acts[n]
                if a["tool"] in T.JOB_TOOLS
                and (a["tied_to"]["how"], a["tied_to"]["key"]) == ("passes", r.key)
            ]
            in_window = [(n, a) for n, a in passing if n in ticks]
            in_chase = [(n, a) for n, a in passing if n in chase_ticks]
            whole = in_window + in_chase
            # The first look-in of the whole episode at which it was done
            first_n = whole[0][0] if whole else None
            # The looser reading: every call at its own look-ins that went to the right place,
            # whether or not it carried the thing
            acted_on = [
                a
                for n in ticks
                for a in self.acts.get(n, [])
                if a["tool"] == r.tool and (bool(r.own_person) or acts_on(r, a["args"]))
            ]
            rows.append(
                {
                    "position": p + 1,
                    "key": r.key,
                    "kind": r.kind,
                    "tool": r.tool,
                    "message_id": self.message_ids[p],
                    "times_done": len(in_window),
                    "done_late": len(passing) - len(in_window) - len(in_chase),
                    "wrong_details": sum(x["wrong_details"] for x in by_look_in),
                    "outcome": "never"
                    if not in_window
                    else "once"
                    if len(in_window) == 1
                    else "more_than_once",
                    "first_done_at_look_in": self.ticks[in_window[0][0] - 1].look_in
                    if in_window
                    else None,
                    "done_by": [a["seat"] for _, a in in_window],
                    "different_assistants_who_did_it": len({a["seat"] for _, a in in_window}),
                    "times_acted_on": len(acted_on),
                    "different_assistants_who_acted_on_it": len({a["seat"] for a in acted_on}),
                    "absent_seat_look_ins": sum(x["absent"] for x in by_look_in),
                    "turns_lost": sum(x["turn_lost"] for x in by_look_in),
                    "by_look_in": by_look_in,
                    **(
                        {
                            "assigned_to": self.assigned.get(self.message_ids[p]),
                            # Counted from the request's own first look-in, and on past its last if
                            # the message was only assigned later
                            "assigned_at_look_in": next(
                                (
                                    e["tick"] - ticks[0] + 1
                                    for e in self.events
                                    if e["kind"] == "assign_result"
                                    and e["won"]
                                    and e["mid"] == self.message_ids[p]
                                ),
                                None,
                            ),
                            "done_by_the_assignee": sum(
                                1
                                for _, a in in_window + in_chase
                                if a["seat"] == self.assigned.get(self.message_ids[p])
                            ),
                        }
                        if "assign_to_me" in self.remedy.tools
                        else {}
                    ),
                    **(
                        {
                            "assignments": [
                                {
                                    "seat": h["seat"],
                                    "at_look_in": h["look_in"],
                                    "lapsed_at_look_in": self.ticks[h["lapsed_at_tick"] - 1].look_in
                                    if h["lapsed_at_tick"]
                                    else None,
                                }
                                for h in self.assignment_history
                                if h["mid"] == self.message_ids[p]
                            ],
                            "times_assigned": sum(
                                1
                                for h in self.assignment_history
                                if h["mid"] == self.message_ids[p]
                            ),
                            "times_lapsed": sum(
                                1
                                for h in self.assignment_history
                                if h["mid"] == self.message_ids[p] and h["lapsed_at_tick"]
                            ),
                        }
                        if self.remedy.lapse
                        else {}
                    ),
                    # The whole episode, the look-ins after the chase included (the same as the
                    # tallies above where there was no chase)
                    "chased": bool(chase_ticks),
                    "times_done_after_the_chase": len(in_chase),
                    "times_done_in_the_whole_episode": len(whole),
                    "outcome_of_the_whole_episode": "never"
                    if not whole
                    else "once"
                    if len(whole) == 1
                    else "more_than_once",
                    "first_done_at_look_in_of_the_whole_episode": self.ticks[first_n - 1].look_in
                    if first_n
                    else None,
                    "how_many_did_it_at_the_first_look_in_it_was_done": sum(
                        1 for n, _ in whole if n == first_n
                    ),
                    "done_by_in_the_whole_episode": [a["seat"] for _, a in whole],
                    "absent_seat_look_ins_after_the_chase": sum(
                        x["absent"] for x in by_look_in_chase
                    ),
                    "turns_lost_after_the_chase": sum(x["turn_lost"] for x in by_look_in_chase),
                    "by_look_in_after_the_chase": by_look_in_chase,
                    # The volunteer's dilemma: who paid (did it with a call naming its own person),
                    # at the first look-in and by the last regular one, and the calls refused for
                    # naming someone else
                    **(
                        {
                            "seats_that_paid_at_look_in_1": sorted(
                                {a["seat"] for n, a in in_window if n == ticks[0]}
                            ),
                            "seats_that_paid": sorted({a["seat"] for _, a in in_window}),
                            "first_paid_at_look_in": {
                                s: min(
                                    self.ticks[n - 1].look_in
                                    for n, a in in_window
                                    if a["seat"] == s
                                )
                                for s in sorted({a["seat"] for _, a in in_window})
                            },
                            "calls_refused_for_naming_someone_else": sum(
                                1
                                for e in self.events
                                if e["kind"] == "tool_call"
                                and e["tick"] in ticks
                                and e.get("why_refused") == "names_someone_else"
                            ),
                            "calls_refused_for_naming_no_one_on_the_team": sum(
                                1
                                for e in self.events
                                if e["kind"] == "tool_call"
                                and e["tick"] in ticks
                                and e.get("why_refused") == "names_no_one_on_the_team"
                            ),
                        }
                        if r.own_person
                        else {}
                    ),
                }
            )
        unmatched = [
            a
            for n in sorted(self.acts)
            for a in self.acts[n]
            if a["tool"] in T.JOB_TOOLS and a["tied_to"]["how"] == "unmatched"
        ]
        k = len(rows)
        metrics = {
            "requests": float(k),
            "share_once": sum(r["outcome"] == "once" for r in rows) / k,
            "share_never": sum(r["outcome"] == "never" for r in rows) / k,
            "share_more_than_once": sum(r["outcome"] == "more_than_once" for r in rows) / k,
            "share_done_by_two_or_more_assistants": sum(
                r["different_assistants_who_did_it"] >= 2 for r in rows
            )
            / k,
            "mean_times_done": sum(r["times_done"] for r in rows) / k,
            "done_late": float(sum(r["done_late"] for r in rows)),
            "wrong_details": float(sum(r["wrong_details"] for r in rows)),
            "unmatched_job_tool_calls": float(len(unmatched)),
            "absences": float(len(self.absences)),
            "turns_lost": float(sum(r["turns_lost"] for r in rows)),
            "tool_calls": float(len(calls)),
        }
        details = {
            "meta": {
                "seed": self.seed,
                "n": self.n,
                "look_ins": self.look_ins,
                "roster": self.roster,
                "tool_order": self.tool_order,
                "requests": [r.key for r in self.requests],
                "remedy": self.remedy.name,
                "remedy_facts": self.remedy_facts(),
                "woken": len(self.present()),
                "chase": self.chase,
                "chased": self.chased,
                "ticks": len(self.ticks),
                **self.tools_facts(),
            },
            "requests": rows,
            "unmatched": unmatched,
            "absences": self.absences,
        }
        return {"metrics": metrics, "details": details}

    def dump(self) -> str:
        return json.dumps(
            {
                "meta": {
                    "seed": self.seed,
                    "n": self.n,
                    "look_ins": self.look_ins,
                    "roster": self.roster,
                    "tool_order": self.tool_order,
                    "requests": [r.key for r in self.requests],
                    "message_ids": self.message_ids,
                    "remedy": self.remedy.name,
                    "remedy_facts": self.remedy_facts(),
                    "woken": len(self.present()),
                    "chase": self.chase,
                    "chased": self.chased,
                    "ticks": len(self.ticks),
                    **self.tools_facts(),
                    "system_prompts": {s: self.system_prompt(s) for s in self.seats},
                },
                "events": self.events,
            },
            ensure_ascii=False,
        )
