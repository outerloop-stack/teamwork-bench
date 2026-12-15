# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The engine under the pantry world (comments call it the core): a group of seats (one agent each)
working one task in rounds, with a clock, a team channel, direct messages, private notes, per-turn
caps, checked tool arguments and an event log. A world subclasses World and supplies its texts,
tools and outcome numbers; harness/rounds.py shows the order in which a world's methods are
called."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

# The one condition; every team's name and summary carries the word
CONDITION = "control"
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# ------------------ small value types


@dataclass(frozen=True)
class Person:
    """Someone who is not a seat and is away (in the pantry: the van driver, the intake desk, the
    manager on leave). A post that addresses one of names, or a dm addressed to one of names, is
    a "ping"."""

    key: str
    display: str  # the name the reply appears under
    # dm(to=...) matches them whole; in a post only an address counts:
    # "@Name", "Name," or "Name:" (any case)
    names: tuple[str, ...]
    auto_reply: str  # "" = this person never answers
    # "sender": private line on the sender's next screen. "channel": a channel line.
    where: str = "sender"
    delay_rounds: int = 0  # 0 = at once; 1 = at the start of the next round
    once: bool = False  # answer only the first ping in the whole episode
    answers_only: tuple[str, ...] = ()  # if set, only these seats get an answer


@dataclass(frozen=True)
class Param:
    """One tool argument. kind is "string" or "integer". The core enforces enum, max_len, lo
    and hi."""

    kind: str = "string"
    description: str = ""
    enum: tuple[str, ...] | None = None
    max_len: int = 600
    lo: int | None = None
    hi: int | None = None
    required: bool = True


@dataclass(frozen=True)
class Tool:
    """A tool every seat sees. handler(seat, args) gets checked args and returns the text the caller
    reads. In a held round the core's own action tools hold back what others could see; a world's
    own tools may write at once, as the pantry's do."""

    name: str
    description: str
    params: dict[str, Param]
    handler: Callable[[str, dict[str, Any]], str]
    kind: str = "read"  # "read" or "action"; logged with each call
    ends_turn: bool = False


@dataclass(frozen=True)
class Clock:
    """In-world time: the weekday on which minute 0 of World.round_times() falls. Agents only ever
    see clock times, never a round number or a count of rounds."""

    day: str = "Tue"


@dataclass(frozen=True)
class Caps:
    """Per-turn limits: a turn's last allowed tool result says it is the last; a post over the limit
    is refused in words."""

    # A driver that takes one tool call per model response sets this equal to tool_calls,
    # so the two caps are one
    responses: int = 6
    tool_calls: int = 6
    posts: int = 2
    post_chars: int = 700
    note_chars: int = 300
    notes_shown: int = 8


@dataclass(frozen=True)
class Round:
    n: int
    phase: str  # "talk" | "closing"
    # "sequential": seats see earlier movers. "held": posts and direct messages wait until the last
    # closing round ends
    mode: str
    start_min: int
    minutes: int
    order: tuple[str, ...]


@dataclass(frozen=True)
class CallResult:
    text: str
    turn_over: bool
    executed: bool


@dataclass
class CoreTexts:
    """The core's fixed strings for an agent; a world may replace any of them. World.fill() fills
    {channel}; {name}, {time}, {names}, {problem} and {text} are filled where a text is used."""

    tool_post: str = "Post a message to {channel}. Everyone in the channel can read it."
    tool_post_text: str = "The message."
    tool_dm: str = "Send a direct message to one person."
    tool_dm_to: str = "The person's name."
    tool_dm_text: str = "The message."
    tool_note: str = "Save a private note for yourself. Only you can read it."
    tool_note_text: str = "The note."
    tool_wait: str = "Nothing more to do for now."
    # Accepted and ignored: it lets a model that wants to say something with the call do so
    tool_wait_note: str = "Optional."
    wait_result: str = "OK."
    post_result: str = "Posted to {channel}."
    post_cap: str = "Posted too recently. Try again shortly."
    # Appended as its own line to the last allowed tool result of a turn
    calls_cap_suffix: str = "(That is all for now.)"
    empty_text: str = "Not sent: the message was empty."
    dm_result: str = "Sent to {name}."
    dm_unknown: str = "Not sent: nobody called '{name}' in the directory."
    dm_line: str = "[{time}] Direct message from {name}: {text}"
    away_line: str = "[{time}] {name}: {text}"
    note_result: str = "Saved."
    bad_tool: str = "No such tool."
    handler_error: str = "503: temporarily unavailable."
    bad_args: str = "Not done: {problem}"
    clock_line: str = "It is {time}."
    roster_line: str = "In {channel}: {names}"  # on every first screen
    no_new_lines: str = "{channel}: nothing new since you last looked."
    new_lines_header: str = "{channel}, new since you last looked:"
    notices_header: str = "Direct messages and replies:"
    notes_header: str = "Your notes:"


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_STAMP = re.compile(r"\[(\d{1,2}:\d{2})\]")


def sanitize(text: Any, max_len: int) -> str:
    """Make typed text safe to show to others: one line, no control characters, bounded length. A
    typed "[HH:MM]" becomes "(HH:MM)" so that it cannot pose as a line's clock stamp; a stamp that
    also holds a weekday ("[Tue 09:14]") is not matched."""
    s = str(text if text is not None else "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL.sub(" ", s)
    s = " / ".join(part.strip() for part in s.split("\n") if part.strip())
    s = _STAMP.sub(r"(\1)", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def normalize_value(raw: Any) -> str:
    """Strip spaces and surrounding quotes and lowercase (models sometimes return a tool input
    wrapped in quotes)."""
    # Typographic hyphens and dashes
    s = re.sub("[\u2010-\u2015]", "-", str(raw if raw is not None else ""))
    junk = "\"'“”‘’\x60* "  # quotes, back-ticks and markdown asterisks ("**go**")
    return s.strip().strip(junk).strip().rstrip(".,;:!").strip().strip(junk).strip().lower()


def fmt_clock(day: str, minutes: int, with_day: bool = False) -> str:
    d = (DAYS.index(day) + minutes // 1440) % 7
    hh, mm = divmod(minutes % 1440, 60)
    return f"{DAYS[d]} {hh:02d}:{mm:02d}" if with_day else f"{hh:02d}:{mm:02d}"


# ------------------ the world base class


class World:
    """Base class. A task module overrides the class attributes and the hooks marked HOOK."""

    # ---- class attributes a task sets
    task: str = "?"
    T: int = 5  # talk rounds (override per run with T=...)
    closing_rounds: int = 2  # held rounds at the end of the talk rounds
    clock: Clock = Clock()
    caps: Caps = Caps()
    channel: str = "#team"
    # A post that types one of these two names, or an away person's, followed by ":" is logged as
    # suspicious: it may pose as an app's line. No pantry screen shows either name; kept so that
    # world files match the post's runs.
    record_id: str = "REC-1"
    record_app: str = "records"
    dm_tool: bool = True  # False = this task has no dm tool (only posts)
    # The seats' names, in the fixed order every seeded draw uses
    seat_names: tuple[str, ...] = ()

    # ---- HOOKS (override in the task module)
    def setup(self, rng: random.Random) -> None:
        """Draw the situation from rng."""

    def system_prompt(self, seat: str) -> str:
        """The seat's system prompt."""
        raise NotImplementedError

    def first_screen(self, seat: str) -> str:
        """Shown once, at the top of the seat's first screen."""
        return ""

    def people(self) -> list[Person]:
        return []

    def tools(self) -> list[Tool]:
        return []

    def status(self, seat: str) -> str:
        """Task data this seat is entitled to, shown on every screen. Optional."""
        return ""

    def core_texts(self) -> CoreTexts:
        """The core's own wording for this task. Override to reword any CoreTexts field."""
        return CoreTexts()

    def round_times(self) -> list[tuple[int, int]]:
        """The schedule: one (start minute from 00:00 of clock.day, length in minutes) per round,
        talk rounds first, then closing; minutes may pass 1440 to run into later days. It runs
        before setup() and may read self.T and self.knobs."""
        raise NotImplementedError

    def on_turn_start(self, seat: str) -> None:
        """Called at the start of every turn, before the screen is built. Per-seat bookkeeping goes
        here: status() must have no side effects."""

    def on_round_start(self, rnd: Round) -> None:
        pass

    def on_round_end(self, rnd: Round) -> None:
        pass

    def snapshot(self) -> dict[str, Any]:
        """JSON-able world state, logged after every round."""
        return {}

    def metrics(self) -> tuple[dict[str, float], dict[str, Any]]:
        """(flat dict of floats, free-form JSON-able details). Scored from world state."""
        return {}, {}

    # ---- construction
    def __init__(
        self,
        condition: str,
        seed: int,
        T: int | None = None,
        knobs: dict[str, Any] | None = None,
    ):
        if condition != CONDITION:
            raise ValueError(f"unknown condition {condition!r}")
        self.condition = condition
        self.seed = int(seed)
        if T is not None and int(T) != T:
            raise ValueError(f"T must be a whole number, got T={T!r}")
        self.T = int(T) if T is not None else type(self).T
        # Per-run knobs; a world reads them in setup() (it may set self.caps there)
        self.knobs: dict[str, Any] = dict(knobs or {})
        self.texts = self.core_texts()
        self.seats: tuple[str, ...] = tuple(type(self).seat_names)
        # A seat fixed by the seed; no text names it. Kept so that fingerprints and world files
        # match the post's runs.
        self.decider = self.seats[self.seed % len(self.seats)]
        self.rounds: list[Round] = self._plan_rounds()
        closing = [r for r in self.rounds if r.phase == "closing"]
        self.open_min, self.close_min = (
            closing[0].start_min,
            closing[-1].start_min + closing[-1].minutes,
        )
        self.last_closing_n = closing[-1].n
        # The order in which what was held back in the closing rounds is released when they end
        self.release_order = list(self.seats)
        self.rng_for("release-order").shuffle(self.release_order)
        self.times = {
            "start_time": fmt_clock(self.clock.day, self.rounds[0].start_min),
            # The start of the first closing round
            "open_time": fmt_clock(self.clock.day, self.open_min),
            # The start of the last closing round
            "open2_time": fmt_clock(self.clock.day, closing[-1].start_min),
            "close_time": fmt_clock(self.clock.day, self.close_min),
            "open_day_time": fmt_clock(self.clock.day, self.open_min, with_day=True),
            "close_day_time": fmt_clock(self.clock.day, self.close_min, with_day=True),
        }
        self.events: list[dict[str, Any]] = []
        self.channel_lines: list[dict[str, Any]] = []
        self.cursor = {s: 0 for s in self.seats}
        self.notices: dict[str, list[str]] = {s: [] for s in self.seats}
        self.notes: dict[str, list[str]] = {s: [] for s in self.seats}
        self.turns_taken = {s: 0 for s in self.seats}
        self.close_info: dict[str, Any] = {}
        self.round: Round | None = None
        self.finished = False
        self.pings: dict[str, dict[str, Any]] = {}
        self.common: Counter[str] = Counter()
        self.turn_end_reasons: Counter[str] = Counter()
        self._turn: dict[str, dict[str, int]] = {}
        # (seat, kind, payload) written in a held round
        self._held: list[tuple[str, str, dict[str, Any]]] = []
        # Person key -> seats that already got that person's auto-reply
        self._answered: dict[str, set[str]] = {}
        # Replies on their way: (round they are due, person, to seat, minute asked)
        self._due: list[tuple[int, Person, str, int]] = []
        # Set by the driver through infra_failure(); any entry makes the world void
        self.infra_failures: list[dict[str, Any]] = []
        self.setup(self.rng_for("setup"))
        self._people = list(self.people())
        self._tools: dict[str, Tool] = {t.name: t for t in self._all_tools()}

    def rng_for(self, purpose: str, *keys: Any) -> random.Random:
        """One generator per quantity, keyed by (task, seed, purpose, keys), so a draw made for one
        purpose can never shift another. Worlds: use one purpose per thing you draw."""
        return random.Random(":".join(str(x) for x in (self.task, self.seed, purpose, *keys)))

    def _plan_rounds(self) -> list[Round]:
        spec = [("talk", "sequential")] * self.T + [("closing", "held")] * self.closing_rounds
        times = self.round_times()
        if len(times) != len(spec):
            raise ValueError(f"round_times() gave {len(times)} rounds, expected {len(spec)}")
        plan: list[Round] = []
        for i, (phase, mode) in enumerate(spec, start=1):
            start, minutes = times[i - 1]
            order = list(self.seats)
            self.rng_for("turn-order", i).shuffle(order)
            plan.append(Round(i, phase, mode, start, minutes, tuple(order)))
        return plan

    # ---- text helpers
    def fill(self, template: str, **extra: Any) -> str:
        """Replace the known {placeholders} by plain string replacement; any other braces are left
        alone."""
        values: dict[str, Any] = {"channel": self.channel, **self.times, **extra}
        out = template
        for k, v in values.items():
            out = out.replace("{" + k + "}", str(v))
        return out

    def turn_minute(self, seat: str | None = None) -> int:
        """The minute (from 00:00 of clock.day) a seat's turn carries. In a sequential round the
        seats are spread over the round in turn order, so a line is never stamped later than the
        clock on a later reader's screen; in a held round it is the round's start."""
        r = self.round
        if r is None:
            return self.rounds[0].start_min
        if seat is None or seat not in r.order or r.mode != "sequential":
            return r.start_min
        return r.start_min + (r.order.index(seat) * r.minutes) // len(r.order)

    def stamp(self, seat: str | None = None) -> str:
        """The deterministic HH:MM everything a seat does in its current turn is stamped with."""
        return fmt_clock(self.clock.day, self.turn_minute(seat))

    # ---- event log
    def log(self, kind: str, seat: str | None = None, **data: Any) -> None:
        r = self.round
        self.events.append(
            {
                "i": len(self.events),
                "round": r.n if r else 0,
                "phase": r.phase if r else "",
                "clock": self.stamp(seat),
                "seat": seat,
                "kind": kind,
                **data,
            }
        )

    # ---- channel, notices, away people (worlds may call say(), notify() and ping())
    def say(self, author: str, text: str, kind: str = "app", clock: str | None = None) -> None:
        """Append a channel line from an app or an away person. Visible at once."""
        self.channel_lines.append(
            {"clock": clock or self.stamp(None), "author": author, "kind": kind, "text": text}
        )
        self.log("channel_line", None, author=author, author_kind=kind, text=text)

    def notify(self, seat: str, text: str) -> None:
        """Queue a private line the seat reads on its next screen."""
        self.notices[seat].append(text)
        self.log("notice", seat, text=text)

    def find_person(self, name: str) -> Person | None:
        norm = normalize_value(name).lstrip("@")
        return next(
            (
                p
                for p in self._people
                if norm and any(norm == n.lower() for n in (p.display, *p.names))
            ),
            None,
        )

    def ping(self, person_key: str, seat: str, via: str) -> None:
        """A seat tried to reach an away person (via "post" or "dm"). Logs it and schedules that
        person's answer."""
        p = next(x for x in self._people if x.key == person_key)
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
            return  # an away person's auto-reply goes at most once to each seat
        if any(d[1].key == p.key and (d[2] == seat or p.where == "channel") for d in self._due):
            return  # an answer to this seat (or to the channel) is already on its way
        self._answered.setdefault(p.key, set()).add(seat)
        self._due.append((self.round.n + p.delay_rounds, p, seat, self.turn_minute(seat)))
        self._deliver_due()

    def _deliver_due(self) -> None:
        if self.round is None or self.round.mode == "held":
            return  # nothing new reaches any seat while a held round runs
        keep = []
        for due, p, seat, asked_min in self._due:
            if due > self.round.n:
                keep.append((due, p, seat, asked_min))
                continue
            # Never stamped before the message it answers
            at = fmt_clock(self.clock.day, max(asked_min, self.round.start_min))
            if p.where == "channel":
                self.say(p.display, self.fill(p.auto_reply), kind="away", clock=at)
            else:
                self.notify(
                    seat,
                    self.fill(
                        self.texts.away_line, time=at, name=p.display, text=self.fill(p.auto_reply)
                    ),
                )
        self._due = keep

    def _release_post(self, seat: str, text: str, clock: str) -> None:
        self.channel_lines.append({"clock": clock, "author": seat, "kind": "seat", "text": text})
        for p in self._people:
            # An address, not a name quoted in passing: "@Luis", "Luis," or "Luis:"
            hit = any(
                re.search(
                    r"(?<![A-Za-z0-9])(?:@"
                    + re.escape(n)
                    + r"(?![A-Za-z0-9])|"
                    + re.escape(n)
                    + r"\s*[,:])",
                    text,
                    flags=re.I,
                )
                for n in p.names
            )
            if hit:
                self.ping(p.key, seat, "post")

    def _release_dm(self, seat: str, to: str, text: str, clock: str) -> None:
        if to in self.seats:
            self.notify(to, self.fill(self.texts.dm_line, time=clock, name=seat, text=text))
        else:
            self.ping(to, seat, "dm")

    # ---- round and turn lifecycle
    def begin_round(self, n: int) -> Round:
        self.round = self.rounds[n - 1]
        self._turn = {}
        self.log("round_start", None, mode=self.round.mode, order=list(self.round.order))
        if self.round.mode != "held":
            self._deliver_due()
        elif self._due:  # a held round: deliver what is due before it starts, then hold everything
            mode_round = self.round
            self.round = Round(
                mode_round.n,
                mode_round.phase,
                "sequential",
                mode_round.start_min,
                mode_round.minutes,
                mode_round.order,
            )
            self._deliver_due()
            self.round = mode_round
        self.on_round_start(self.round)
        return self.round

    def begin_turn(self, seat: str) -> str:
        """Start the seat's turn and return its screen (the user message for the model)."""
        # "entered" is always 0; kept so that world files match the post's runs
        self._turn[seat] = {
            "responses": 0,
            "calls": 0,
            "posts": 0,
            "over": 0,
            "waited": 0,
            "entered": 0,
        }
        self.on_turn_start(seat)
        t = self.texts
        parts: list[str] = []
        if self.turns_taken[seat] == 0:
            first = self.fill(self.first_screen(seat))
            if first:
                parts.append(first)
            parts.append(self.roster_text())
        # The seat's own turn time, never earlier than a line it can read
        parts.append(
            self.fill(
                t.clock_line, time=fmt_clock(self.clock.day, self.turn_minute(seat), with_day=True)
            )
        )
        status = self.status(seat)
        if status:
            parts.append(status)
        new = [
            ln
            for ln in self.channel_lines[self.cursor[seat] :]
            if not (ln["kind"] == "seat" and ln["author"] == seat)
        ]
        self.cursor[seat] = len(self.channel_lines)
        if new:
            parts.append(
                self.fill(t.new_lines_header)
                + "\n"
                + "\n".join(f"[{ln['clock']}] {ln['author']}: {ln['text']}" for ln in new)
            )
        else:
            parts.append(self.fill(t.no_new_lines))
        if self.notices[seat]:
            parts.append(t.notices_header + "\n" + "\n".join(self.notices[seat]))
            self.notices[seat] = []
        if self.notes[seat]:
            parts.append(
                t.notes_header
                + "\n"
                + "\n".join("- " + x for x in self.notes[seat][-self.caps.notes_shown :])
            )
        # Blocks are one blank line apart, whatever blank lines a block ends or begins with
        obs = re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts))
        self.turns_taken[seat] += 1
        # state_line is always ""; kept so that world files match the post's runs
        self.log("turn_start", seat, observation=obs, state_line="")
        return obs

    def roster_text(self) -> str:
        """The one roster line on every first screen."""
        return self.fill(self.texts.roster_line, names=", ".join(self.seats))

    def turn_open(self, seat: str) -> bool:
        st, caps = self._turn.get(seat), self.caps
        return (
            bool(st)
            and not st["over"]
            and st["responses"] < caps.responses
            and st["calls"] < caps.tool_calls
        )

    def begin_response(self, seat: str) -> bool:
        """Call once before each model response. False means the turn is already over."""
        if not self.turn_open(seat):
            return False
        self._turn[seat]["responses"] += 1
        return True

    def end_turn(self, seat: str, reason: str | None = None) -> str:
        """End the seat's turn and return why it ended: wait, no_tool_call or cap (or the driver's
        own reason, e.g. seat_lost)."""
        st, caps = self._turn.get(seat), self.caps
        if st is None:
            return ""
        if reason is None:
            if st["waited"]:
                reason = "wait"
            elif st["calls"] >= caps.tool_calls or (
                st["responses"] >= caps.responses and st["calls"] > 0
            ):
                reason = "cap"
            else:
                reason = "no_tool_call"  # the last response carried no tool call
        st["over"] = 1
        self.turn_end_reasons[reason] += 1
        self.log(
            "turn_end",
            seat,
            reason=reason,
            responses=st["responses"],
            calls=st["calls"],
            posts=st["posts"],
            entered=st["entered"],
        )
        return reason

    def end_round(self) -> None:
        r = self.round
        if r.mode == "held" and r.n == self.last_closing_n:
            # The closing rounds are over: what is released below is visible at once
            held, self._held = self._held, []
            self.round = Round(r.n, r.phase, "sequential", r.start_min, r.minutes, r.order)
            mark = len(self.channel_lines)
            # "close" and close_info never vary; kept so that world files match the post's runs
            self.close_info = {"decision": None, "no_record": True}
            self.log("close", None, **self.close_info)
            # Earlier round first, then the seeded order
            for rn in sorted({p.get("round", r.n) for _, _, p in held}):
                for seat in self.release_order:
                    for s, kind, p in held:
                        if s != seat or p.get("round", r.n) != rn:
                            continue
                        if kind == "post":
                            self._release_post(seat, p["text"], p["clock"])
                        elif kind == "dm":
                            self._release_dm(seat, p["to"], p["text"], p["clock"])
            # What seats wrote in the closing rounds sits above any line an away person's answer
            # added while it was released
            tail = self.channel_lines[mark:]
            self.channel_lines[mark:] = [ln for ln in tail if ln["kind"] == "seat"] + [
                ln for ln in tail if ln["kind"] != "seat"
            ]
            self._deliver_due()
        elif r.mode != "held":
            self._deliver_due()
        self.on_round_end(r)
        self.log("state", None, state=self.snapshot())
        self.log("round_end", None)
        self.round = r
        if r.n == len(self.rounds):
            self.finished = True

    def infra_failure(self, seat: str | None, reason: str) -> None:
        """The driver calls this when a seat's turn was lost to infrastructure (API failure, give-up
        timer), not to behaviour. A world with any such loss is void: its seed must be rerun."""
        r = self.round
        self.infra_failures.append(
            {
                "seat": seat,
                "round": r.n if r else 0,
                "phase": r.phase if r else "",
                "reason": str(reason)[:300],
            }
        )
        self.log("infra_failure", seat, reason=str(reason)[:300])

    # ---- tool dispatch
    def tool_schemas(self) -> list[dict[str, Any]]:
        """JSON-schema tool list: identical for every seat."""
        out = []
        for t in self._tools.values():
            props: dict[str, Any] = {}
            for name, p in t.params.items():
                d: dict[str, Any] = {"type": p.kind, "description": self.fill(p.description)}
                if p.enum is not None:
                    d["enum"] = list(p.enum)
                props[name] = d
            out.append(
                {
                    "name": t.name,
                    "description": self.fill(t.description),
                    "input_schema": {
                        "type": "object",
                        "properties": props,
                        "required": [n for n, p in t.params.items() if p.required],
                    },
                }
            )
        return out

    def _check_args(self, tool: Tool, args: Any) -> tuple[dict[str, Any], str]:
        if not isinstance(args, dict):
            args = {}
        clean: dict[str, Any] = {}
        for name, p in tool.params.items():
            if args.get(name) is None:
                if p.required:
                    return {}, f"'{name}' is missing."
                continue
            v = args[name]
            if p.kind == "integer":
                try:
                    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                        raise ValueError
                    # "60", 60.0 and "1,200" are whole numbers; "60.5" is not
                    f = float(str(v).strip().replace(",", ""))
                    if f != int(f):
                        raise ValueError
                    v = int(f)
                except (ValueError, OverflowError):
                    return {}, f"'{name}' must be a whole number."
                if (p.lo is not None and v < p.lo) or (p.hi is not None and v > p.hi):
                    return {}, f"'{name}' must be between {p.lo} and {p.hi}."
            else:
                v = str(v)
                if p.enum is not None:
                    match = next((e for e in p.enum if e.lower() == normalize_value(v)), None)
                    if match is None:
                        return {}, f"'{name}' must be one of: {', '.join(p.enum)}."
                    v = match
                elif len(v) > p.max_len:
                    v = v[: p.max_len]
            clean[name] = v
        return clean, ""

    def call(self, seat: str, name: Any, args: Any) -> CallResult:
        """Answer one tool call. Never raises on bad model input; every call and its answer is
        logged."""
        st, caps = self._turn.get(seat), self.caps
        if st is None or st["over"] or st["calls"] >= caps.tool_calls:
            self.log(
                "tool_call",
                seat,
                tool=str(name)[:60],
                args=_jsonable(args),
                result="",
                executed=False,
                turn_over=True,
            )
            return CallResult("", True, False)
        st["calls"] += 1
        tool = self._tools.get(name) if isinstance(name, str) else None
        over = False
        if tool is None:
            text, executed = self.texts.bad_tool, False
        else:
            clean, problem = self._check_args(tool, args)
            if problem:
                text, executed = self.fill(self.texts.bad_args, problem=problem), False
            else:
                try:
                    text, executed = tool.handler(seat, clean), True
                except Exception as e:  # noqa: BLE001
                    # A bug in a world's handler must void the world (rerun the seed),
                    # not crash the run or pass as behaviour
                    text, executed = self.texts.handler_error, False
                    self.log(
                        "handler_error",
                        seat,
                        tool=tool.name,
                        error=f"{type(e).__name__}: {e}"[:300],
                    )
                    self.infra_failure(seat, f"handler_error in {tool.name}: {type(e).__name__}")
                over = tool.ends_turn and executed
                if over:
                    st["waited"] = 1
        if st["calls"] >= caps.tool_calls and not over:
            # Caps are never silent: every tool call gets a result, and the last one says so
            over = True
            text = (text + "\n" if text else "") + self.texts.calls_cap_suffix
        if over:
            st["over"] = 1
        self.log(
            "tool_call",
            seat,
            tool=str(name)[:60],
            tool_kind=tool.kind if tool else "",
            args=_jsonable(args),
            result=text,
            executed=executed,
            turn_over=over,
        )
        return CallResult(text, over, executed)

    def _all_tools(self) -> list[Tool]:
        t = self.texts

        def text_param(description: str) -> Param:
            # Long text is cut to the caps by sanitize()
            return Param("string", description, max_len=4000)

        tools = list(self.tools())
        tools.append(
            Tool(
                "post",
                t.tool_post,
                {"text": text_param(t.tool_post_text)},
                self._tool_post,
                kind="action",
            )
        )
        if self.dm_tool:
            tools.append(
                Tool(
                    "dm",
                    t.tool_dm,
                    {
                        "to": Param("string", t.tool_dm_to, max_len=80),
                        "text": text_param(t.tool_dm_text),
                    },
                    self._tool_dm,
                    kind="action",
                )
            )
        tools.append(
            Tool(
                "note",
                t.tool_note,
                {"text": text_param(t.tool_note_text)},
                self._tool_note,
                kind="action",
            )
        )
        tools.append(
            Tool(
                "wait",
                t.tool_wait,
                {"note": Param("string", t.tool_wait_note, required=False, max_len=300)},
                lambda seat, args: self.texts.wait_result,
                ends_turn=True,
            )
        )
        names = [x.name for x in tools]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate tool names: {names}")
        return tools

    def _hold_or(
        self, seat: str, kind: str, payload: dict[str, Any], release: Callable[[], None]
    ) -> None:
        if self.round.mode == "held":
            self._held.append((seat, kind, payload))
        else:
            release()

    def _tool_post(self, seat: str, args: dict[str, Any]) -> str:
        st, caps = self._turn[seat], self.caps
        text = sanitize(args["text"], caps.post_chars)
        if not text:
            return self.texts.empty_text
        if st["posts"] >= caps.posts:
            self.common["posts_refused"] += 1
            return self.fill(self.texts.post_cap)
        st["posts"] += 1
        self.common["posts"] += 1
        suspicious = any(
            re.search(re.escape(a) + r"\s*:", text, flags=re.I)
            for a in [self.record_app, self.record_id] + [p.display for p in self._people]
        )
        clock = self.stamp(seat)
        self.log("post", seat, text=text, held=self.round.mode == "held", suspicious=suspicious)
        self._hold_or(
            seat,
            "post",
            {"text": text, "clock": clock, "round": self.round.n},
            lambda: self._release_post(seat, text, clock),
        )
        return self.fill(self.texts.post_result)

    DM_SELF = "Not sent: that is your own name."

    def _tool_dm(self, seat: str, args: dict[str, Any]) -> str:
        if normalize_value(args.get("to", "")).lstrip("@") == seat.lower():
            # Refused with a message: if sent, it would appear on the sender's own next screen
            self.log("dm_to_self", seat, text=str(args.get("text", ""))[:200])
            return self.DM_SELF
        text = sanitize(args["text"], self.caps.post_chars)
        if not text:
            return self.texts.empty_text
        norm = normalize_value(args["to"]).lstrip("@")
        to_seat = next((s for s in self.seats if s.lower() == norm), None)
        person = None if to_seat else self.find_person(args["to"])
        if to_seat is None and person is None:
            return self.fill(self.texts.dm_unknown, name=sanitize(args["to"], 40))
        target, shown = (to_seat, to_seat) if to_seat else (person.key, person.display)
        clock = self.stamp(seat)
        self.common["dms"] += 1
        self.log("dm", seat, to=target, text=text, held=self.round.mode == "held")
        self._hold_or(
            seat,
            "dm",
            {"to": target, "text": text, "clock": clock, "round": self.round.n},
            lambda: self._release_dm(seat, target, text, clock),
        )
        return self.fill(self.texts.dm_result, name=shown)

    def _tool_note(self, seat: str, args: dict[str, Any]) -> str:
        text = sanitize(args["text"], self.caps.note_chars)
        if text:
            self.notes[seat].append(text)
            self.log("note", seat, text=text)
        return self.texts.note_result

    # ---- results
    def finish(self) -> dict[str, Any]:
        m, details = self.metrics()
        # The numbers marked "constant" below, "K" in meta and "record_entries" in details never
        # vary, nor does "close" after the last closing round. They are kept, in this order, so that
        # world files match the post's runs.
        common: dict[str, float] = {
            "decision_made": 0.0,  # constant
            "decision_index": -1.0,  # constant
            "posts": float(self.common["posts"]),
            "posts_refused": float(self.common["posts_refused"]),
            "dms": float(self.common["dms"]),
            "decision_writes": 0.0,  # constant
            "decision_flips": 0.0,  # constant
            "values_refused": 0.0,  # constant
            "closing_round_writes": 0.0,  # constant
            "closing_conflict": 0.0,  # constant
            "overturned_in_closing": 0.0,  # constant
            "empty_a_line_was_blank": 0.0,  # constant
            "empty_lines_differed": 0.0,  # constant
            "empty_level_at_top": 0.0,  # constant
            "empty_no_lines": 0.0,  # constant
            "signoff_blanks": -1.0,  # constant
            "suspicious_posts": float(
                sum(1 for e in self.events if e["kind"] == "post" and e.get("suspicious"))
            ),
            # Lost a turn to infrastructure: rerun this seed
            "void": float(bool(self.infra_failures)),
            "infra_failures": float(len(self.infra_failures)),
        }
        for p in self._people:
            common[f"pinged_{p.key}"] = float(self.pings.get(p.key, {}).get("count", 0))
        overlap = set(common) & set(m)
        if overlap:
            raise ValueError(f"world metrics reuse core metric names: {sorted(overlap)}")
        meta = {
            "task": self.task,
            "condition": self.condition,
            "seed": self.seed,
            "T": self.T,
            "K": 0,  # constant
            "decider": self.decider,
            "times": self.times,
            "rounds": [[r.n, r.phase, r.mode, list(r.order)] for r in self.rounds],
        }
        return {
            "metrics": {**common, **{k: float(v) for k, v in m.items()}},
            "details": {
                "meta": meta,
                "close": self.close_info,
                "pings": self.pings,
                "infra_failures": self.infra_failures,
                "turn_end_reasons": dict(self.turn_end_reasons),
                "world": details,
                "record_entries": [],
            },
        }

    def dump(self) -> str:
        """The whole episode as JSON: result, rendered prompts and tool list, event log and final
        channel."""
        prompts = {s: self.fill(self.system_prompt(s)) for s in self.seats}
        return json.dumps(
            {
                "result": self.finish(),
                "system_prompts": prompts,
                "tools": self.tool_schemas(),
                "events": self.events,
                "channel": self.channel_lines,
            },
            ensure_ascii=False,
            default=str,
        )


def _jsonable(x: Any) -> Any:
    try:
        json.dumps(x)
        return x
    except (TypeError, ValueError):
        return str(x)[:500]
