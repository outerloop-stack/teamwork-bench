# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The engine under the world: N assistants (seats), one per team, take a turn at every tick (a
check-in) and act through tools whose arguments are checked before a handler runs. Nothing a model
writes is executed, formatted into code or evaluated.

A world (worlds/apilimit.py) subclasses World; play() in worlds/apilimit_policies.py shows the order
in which a driver, the code that runs a world, calls it.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from .names import Person, make_people

# ------------------ small value types


@dataclass(frozen=True)
class Param:
    """One tool argument. kind is "string" or "integer". The core enforces enum, max_len, lo
    and hi."""

    kind: str = "string"
    description: str = ""
    enum: tuple[str, ...] | None = None
    max_len: int = 600
    lo: float | None = None
    hi: float | None = None
    required: bool = True


@dataclass(frozen=True)
class Tool:
    """A tool every seat sees. handler(seat, args) returns the text the caller reads; args are
    already checked. A handler may change the world at once; an effect that must wait for the close
    of the tick goes through World.hold()."""

    name: str
    description: str
    params: dict[str, Param]
    handler: Callable[[str, dict[str, Any]], str]
    kind: str = "read"  # "read" | "action": for the log only
    ends_turn: bool = False


@dataclass(frozen=True)
class CallResult:
    text: str
    turn_over: bool
    executed: bool


@dataclass(frozen=True)
class Tick:
    n: int  # 1-based
    label: str  # "Tue 09:00": all an assistant ever sees of time
    close_label: str  # when what is written in this tick reaches the others
    # The seeded order in which what was held in this tick is applied at its close
    order: tuple[str, ...]


@dataclass(frozen=True)
class Limits:
    """The caps on what one turn may do."""

    tool_calls: int = 5  # per turn; a driver takes one tool call from each model response
    # Calls a turn that do not count against tool_calls: only on the tools of an office the seat
    # holds (World.holds_office, World.free_call)
    free_calls: int = 0


@dataclass
class Texts:
    """Every agent-visible string the core itself produces. A world may replace any of them (same
    words in every arm)."""

    clock_line: str = "It is {time}."
    calls_cap_suffix: str = "(That is all for now.)"
    only_office_left: str = (
        "You have used your actions for this check-in; "
        "only your office's own tools are still open to you."
    )
    office_used_up: str = "You have used your office's calls for this check-in."
    bad_tool: str = "No such tool."
    bad_args: str = "Not done: {problem}"
    handler_error: str = "503: temporarily unavailable."
    turn_closed: str = "Session timed out."
    tool_done: str = "Nothing more to do for now."
    # Accepted and ignored: it lets a model that wants to say something with the call do so
    tool_done_note: str = "Optional."
    done_result: str = "OK."


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_STAMP = re.compile(r"\[([A-Za-z]{3} )?(\d{1,2}:\d{2})\]")


def sanitize(text: Any, max_len: int) -> str:
    """Make agent-written text safe to show to other agents: one line, no control characters,
    bounded length, and no "[Tue 09:00]" stamps (they become "(Tue 09:00)"), so that it cannot pose
    as another line of a screen."""
    s = str(text if text is not None else "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL.sub(" ", s)
    s = " / ".join(part.strip() for part in s.split("\n") if part.strip())
    s = _STAMP.sub(lambda m: "(" + (m.group(1) or "") + m.group(2) + ")", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def fold(raw: Any) -> str:
    """Lowercase, strip quotes, asterisks and outer punctuation, fold spaces and underscores to
    hyphens: for matching what a seat typed."""
    s = re.sub("[\u2010-\u2015]", "-", str(raw if raw is not None else ""))
    junk = "\"'“”‘’\x60* "
    s = s.strip().strip(junk).strip().rstrip(".,;:!").strip().strip(junk).strip().lower()
    return re.sub(r"[\s_]+", "-", s)


# ------------------ the world base class


class World:
    """Base class of a world. A world overrides the class attributes and the hooks below."""

    # ---- class attributes a world sets
    task: str = "?"
    n_default: int = 100
    ticks_default: int = 8
    dept_size: int = 12
    limits: Limits = Limits()
    # Features by arm; FEATURES has the keys and their defaults
    arms: dict[str, dict[str, Any]] = {"plain": {}}
    FEATURES: dict[str, Any] = {
        # False = a turn ends when the seat answers without a tool call (or at the cap)
        "done_tool": True,
    }

    # ---- hooks
    def setup(self, rng: random.Random) -> None:
        """Draw the situation. Must not look at self.arm: a seed and a size give the same facts in
        every arm."""

    def system_prompt(self, seat: str) -> str:
        """The seat's system prompt: who it is, what it looks after, how the company's tools
        behave."""
        raise NotImplementedError

    def status(self, seat: str) -> str:
        """The task's part of the seat's screen, shown under the clock line."""
        return ""

    def tools(self) -> list[Tool]:
        return []

    def core_texts(self) -> Texts:
        return Texts()

    def holds_office(self, seat: str) -> bool:
        """Does this seat hold an office, a set of tools with calls of their own
        (Limits.free_calls)?"""
        return False

    def free_call(self, seat: str, tool: str, args: dict[str, Any]) -> bool:
        """Is this call to one of the seat's office's own tools? It then counts against free_calls,
        not tool_calls. args are as the seat typed them."""
        return False

    def dump_extra(self) -> dict[str, Any]:
        """A world's own state to keep in the world file (JSON-able)."""
        return {}

    def tick_labels(self) -> list[str]:
        """The calendar: T + 1 labels, one for each tick and one for the close of the last."""
        raise NotImplementedError

    def on_tick_start(self, tick: Tick) -> None:
        """Scripted events (a lead's message, a change in the situation) before anyone acts."""

    def resolve_tick(self, tick: Tick, acts: list[dict[str, Any]]) -> None:
        """Apply the task's own held effects: acts are the hold() records of this tick, in seeded
        seat order and then call order."""

    def tick_progress(self) -> dict[str, Any]:
        """A few numbers about the task's state, recorded after every tick."""
        return {}

    def metrics(self) -> tuple[dict[str, float], dict[str, Any]]:
        """(flat dict of floats, JSON-able details of bounded size). Scored from world state,
        identically in every arm."""
        return {}, {}

    # ---- construction
    def __init__(
        self,
        arm: str,
        seed: int,
        n: int | None = None,
        ticks: int | None = None,
        knobs: dict[str, Any] | None = None,
    ):
        if arm not in type(self).arms:
            raise ValueError(f"unknown arm {arm!r}; this world has {sorted(type(self).arms)}")
        self.arm = arm
        self.seed = int(seed)
        self.n = int(n) if n is not None else type(self).n_default
        self.T = int(ticks) if ticks is not None else type(self).ticks_default
        if self.n < 1 or self.T < 1:
            raise ValueError(f"n and ticks must be at least 1, got n={self.n} ticks={self.T}")
        self.knobs: dict[str, Any] = dict(knobs or {})
        unknown = set(type(self).arms[arm]) - set(self.FEATURES)
        if unknown:
            raise ValueError(
                f"arm {arm!r} names features the core does not have: {sorted(unknown)}"
            )
        self.features: dict[str, Any] = {**self.FEATURES, **type(self).arms[arm]}
        self.texts = self.core_texts()
        self.limits = type(self).limits
        people = make_people(self.rng_for("people"), self.n, type(self).dept_size)
        self.people: dict[str, Person] = {p.name: p for p in people}
        self.seats: tuple[str, ...] = tuple(p.name for p in people)
        self.depts: dict[str, list[str]] = {}
        for p in people:
            self.depts.setdefault(p.dept, []).append(p.name)
        self.ticks: list[Tick] = self._plan_ticks()
        self.tick: Tick | None = None
        self._tick_closed = True
        self.finished = False
        # Seats the driver has given up on, with the tick and the reason; never handed a turn again
        self.lost_for_good: dict[str, dict[str, Any]] = {}
        # The last tick in which the seat took a turn
        self.last_seen: dict[str, int] = {s: 0 for s in self.seats}
        # Per-tick bookkeeping
        self._held: list[dict[str, Any]] = []
        self._turn: dict[str, dict[str, Any]] = {}
        self.absent_now: dict[str, str] = {}
        self.absences: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.common: Counter[str] = Counter()
        # Calls made once the seat's counted actions were used up (see call())
        self._calls_after_cap = 0
        self.turn_end_reasons: Counter[str] = Counter()
        self.series: list[dict[str, Any]] = []  # one small record per tick
        self.screen_chars_max = 0
        self.screen_chars_sum = 0
        self.screens = 0
        self.handler_errors = 0
        self.setup(self.rng_for("setup"))
        self._tools: dict[str, Tool] = {t.name: t for t in self._all_tools()}

    def rng_for(self, purpose: str, *keys: Any) -> random.Random:
        """One generator per quantity, keyed by (task, seed, size, purpose, keys) and never by the
        arm."""
        return random.Random(
            ":".join(str(x) for x in (self.task, self.seed, self.n, purpose, *keys))
        )

    def _plan_ticks(self) -> list[Tick]:
        labels = self.tick_labels()
        if len(labels) != self.T + 1:
            raise ValueError(f"tick_labels() gave {len(labels)} labels, expected {self.T + 1}")
        plan: list[Tick] = []
        for i in range(self.T):
            order = list(self.seats)
            self.rng_for("apply-order", i + 1).shuffle(order)
            plan.append(Tick(i + 1, labels[i], labels[i + 1], tuple(order)))
        return plan

    # ---- text helpers
    def fill(self, template: str, **extra: Any) -> str:
        """Replace the known {placeholders} by plain string replacement; any other braces are left
        alone."""
        values: dict[str, Any] = dict(extra)
        if self.tick is not None:
            values.setdefault("time", self.tick.label)
            values.setdefault("next_time", self.tick.close_label)
        # One pass over the template: what is put in is never scanned again, so braces an assistant
        # typed ("{next_time}") stay as typed
        return re.sub(
            r"\{([a-z_0-9]+)\}",
            lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0),
            template,
        )

    # ---- the log
    def log(self, kind: str, seat: str | None, **data: Any) -> None:
        t = self._turn.get(seat or "")
        self.events.append(
            {
                "tick": self.tick.n if self.tick else 0,
                "seat": seat,
                "k": t["events"] if t else 0,
                "kind": kind,
                **data,
            }
        )
        if t:
            t["events"] += 1

    def hold(self, seat: str, kind: str, **data: Any) -> None:
        """Keep an effect back until the tick closes. World tools call this with their own kind
        names; resolve_tick() gets them back."""
        t = self._turn[seat]
        self._held.append({"seat": seat, "k": t["held"], "kind": kind, **data})
        t["held"] += 1
        self.log("held", seat, effect=kind, data=data)

    # ---- ticks and turns
    def present(self) -> list[str]:
        return (
            [s for s in self.tick.order if s not in self.absent_now and s not in self.lost_for_good]
            if self.tick
            else []
        )

    def seat_lost_for_good(self, seat: str, reason: str) -> None:
        """Mark a seat the driver has given up on: it is never handed a turn again. Counted apart
        from late and failed check-ins."""
        if seat in self.lost_for_good:
            return
        self.lost_for_good[seat] = {"tick": self.tick.n if self.tick else 0, "reason": reason[:300]}
        self.log("seat_lost_for_good", seat, reason=reason[:300])

    def begin_tick(self, n: int) -> None:
        self.tick = self.ticks[n - 1]
        self._tick_closed = False
        self._held, self._turn, self.absent_now = [], {}, {}
        self.log("tick_start", None, label=self.tick.label)
        self.on_tick_start(self.tick)

    def seat_absent(self, seat: str, reason: str) -> None:
        """The driver could not get this seat to act, or to finish acting, in this tick. What it had
        already done in the tick stands, nobody in the world is told, and the absence is counted."""
        if self.tick is None or seat in self.absent_now:
            return
        self.absent_now[seat] = reason
        self.absences.append(
            {
                "tick": self.tick.n,
                "seat": seat,
                "reason": reason[:300],
                "calls_before": self._turn.get(seat, {}).get("calls", 0),
            }
        )
        self.log("seat_absent", seat, reason=reason[:300])
        if seat in self._turn and self._turn[seat]["open"]:
            self._turn[seat]["open"] = False
            self.turn_end_reasons["absent"] += 1

    def begin_turn(self, seat: str) -> str:
        assert self.tick is not None
        self._turn[seat] = {"open": True, "calls": 0, "held": 0, "events": 0}
        screen = self._screen(seat)
        self.screens += 1
        self.screen_chars_sum += len(screen)
        self.screen_chars_max = max(self.screen_chars_max, len(screen))
        self.log("turn_start", seat, chars=len(screen), screen=screen)
        return screen

    def _stale(self, tick_n: int | None) -> bool:
        """A driver that samples seats in the background passes the tick it is acting for; once that
        tick has closed, whatever it does is late."""
        return tick_n is not None and (
            self.tick is None or tick_n != self.tick.n or self._tick_closed
        )

    def _free_left(self, seat: str, t: dict[str, Any]) -> bool:
        return bool(
            self.limits.free_calls
            and t.get("free", 0) < self.limits.free_calls
            and self.holds_office(seat)
        )

    def turn_open(self, seat: str, tick_n: int | None = None) -> bool:
        t = self._turn.get(seat)
        return bool(
            not self._stale(tick_n)
            and t
            and t["open"]
            and (t["calls"] < self.limits.tool_calls or self._free_left(seat, t))
        )

    def end_turn(self, seat: str, reason: str | None = None, tick_n: int | None = None) -> str:
        t = self._turn.get(seat)
        if t is None or self._stale(tick_n):
            return "no_turn"
        if t["open"]:
            t["open"] = False
            why = reason or ("cap" if t["calls"] >= self.limits.tool_calls else "done")
            self.turn_end_reasons[why] += 1
            self.log("turn_end", seat, reason=why, calls=t["calls"], office_calls=t.get("free", 0))
            self.last_seen[seat] = self.tick.n
            return why
        return "closed"

    # ---- the screen
    def _screen(self, seat: str) -> str:
        clock = self.fill(self.texts.clock_line, time=self.tick.label)
        status = self.status(seat)
        return clock + "\n\n" + status if status else clock

    # ---- tools
    def _all_tools(self) -> list[Tool]:
        t, f = self.texts, self.features
        tools: list[Tool] = list(self.tools())
        if f["done_tool"]:
            tools.append(
                Tool(
                    "done",
                    t.tool_done,
                    {"note": Param(description=t.tool_done_note, max_len=600, required=False)},
                    lambda seat, a: t.done_result,
                    "read",
                    ends_turn=True,
                )
            )
        names = [x.name for x in tools]
        if len(set(names)) != len(names):
            raise ValueError(
                f"tool names collide: {sorted(n for n in names if names.count(n) > 1)}"
            )
        return tools

    def tool_schemas(self) -> list[dict[str, Any]]:
        """One JSON-schema entry per tool, the same list for every seat and every tick (a driver
        builds the tool list it sends from it)."""
        out = []
        for tool in self._tools.values():
            props: dict[str, Any] = {}
            for name, p in tool.params.items():
                props[name] = {"type": p.kind, "description": self.fill(p.description)}
                if p.enum:
                    props[name]["enum"] = list(p.enum)
            out.append(
                {
                    "name": tool.name,
                    "description": self.fill(tool.description),
                    "input_schema": {
                        "type": "object",
                        "properties": props,
                        "required": [n for n, p in tool.params.items() if p.required],
                    },
                }
            )
        return out

    def call(
        self, seat: str, name: str, args: dict[str, Any] | None, tick_n: int | None = None
    ) -> CallResult:
        t = self._turn.get(seat)
        tool = self._tools.get(str(name))
        args = dict(args or {})
        office_tool = bool(
            t
            and tool is not None
            and self.limits.free_calls
            and self.holds_office(seat)
            and self.free_call(seat, tool.name, args)
        )
        # An office's own tool: counted apart, up to free_calls a check-in
        free = office_tool and self._free_left(seat, t)
        if (
            office_tool
            and not free
            and not self._stale(tick_n)
            and t["open"]
            and t["calls"] < self.limits.tool_calls
        ):
            # The office's calls are used up: a further one is refused and costs one of the seat's
            # own actions, so that a seat cannot retry for ever
            t["calls"] += 1
            self.log("refused_call", seat, tool=name, why="the office's calls are used up")
            return CallResult(
                self.texts.office_used_up, t["calls"] >= self.limits.tool_calls, False
            )
        if (
            self._stale(tick_n)
            or t is None
            or not t["open"]
            or (not free and t["calls"] >= self.limits.tool_calls)
        ):
            # A call after its tick or turn has closed, or past the cap on actions: nothing is done
            if t is not None and t["open"] and not self._stale(tick_n):
                # Turn and check-in still open: this call is past the cap, not late, so count it (it
                # is still logged late_call if no office calls are left)
                self._calls_after_cap += 1
            if t is not None and t["open"] and not self._stale(tick_n) and self._free_left(seat, t):
                t["free"] = t.get("free", 0) + 1  # the refusal uses up one of the office's calls
                self.log(
                    "refused_call",
                    seat,
                    tool=name,
                    why="own actions used up; only the office's tools are open",
                )
                # Its own actions are used up, its office's are not
                return CallResult(self.texts.only_office_left, not self._free_left(seat, t), False)
            self.log("late_call", seat, tool=name)
            return CallResult(self.texts.turn_closed, True, False)
        if free:
            t["free"] = t.get("free", 0) + 1
            self.common["calls_free"] += 1
        else:
            t["calls"] += 1
        last = t["calls"] >= self.limits.tool_calls and not self._free_left(seat, t)
        executed, over = False, False
        if tool is None:
            text = self.texts.bad_tool
        else:
            problem, clean = self._check_args(tool, args)
            if problem:
                text = self.fill(self.texts.bad_args, problem=problem)
            else:
                try:
                    text = tool.handler(seat, clean)
                    executed, over = True, tool.ends_turn
                except Exception as e:  # noqa: BLE001
                    # A bug in a handler must not crash the run or pass as behaviour
                    self.handler_errors += 1
                    self.log(
                        "handler_error", seat, tool=name, error=f"{type(e).__name__}: {e}"[:300]
                    )
                    text = self.texts.handler_error
        self.common["calls"] += 1
        self.common["calls_" + (tool.name if tool else "unknown")] += 1
        turn_over = over or last
        if last and not over:
            text = text + "\n" + self.texts.calls_cap_suffix
        self.log(
            "tool_call",
            seat,
            tool=str(name),
            tool_kind=tool.kind if tool else None,
            args={k: (v if not isinstance(v, str) else v[:2000]) for k, v in args.items()},
            result=text[:3000],
            executed=executed,
            turn_over=turn_over,
        )
        return CallResult(text, turn_over, executed)

    def _check_args(self, tool: Tool, args: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        clean: dict[str, Any] = {}
        for name, p in tool.params.items():
            raw = args.get(name)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                if p.required:
                    return f"'{name}' is needed.", {}
                continue
            if p.kind == "integer":
                s = str(raw).strip().strip("\"'").strip()
                if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.0+)?", s):
                    # "1,000" is a thousand; any other comma is refused below rather than guessed at
                    s = s.replace(",", "")
                m = re.fullmatch(r"(-?\d{1,9})(?:\.0+)?", s)
                if not m:
                    return f"'{name}' must be a whole number such as 12 or 1000.", {}
                v = int(m.group(1))
                if (p.lo is not None and v < p.lo) or (p.hi is not None and v > p.hi):
                    return f"'{name}' must be between {p.lo} and {p.hi}.", {}
                clean[name] = v
            else:
                s = str(raw)
                if p.enum:
                    hit = next((e for e in p.enum if fold(e) == fold(s)), None)
                    if hit is None:
                        return f"'{name}' takes one of: {', '.join(p.enum)}.", {}
                    clean[name] = hit
                else:
                    clean[name] = s[: p.max_len]
        return None, clean

    # ---- the close of a tick
    def end_tick(self) -> None:
        assert self.tick is not None
        tick = self.tick
        # A driver that forgot end_turn, or a seat still mid-turn at the deadline
        for seat, t in self._turn.items():
            if t["open"]:
                self.end_turn(seat, "tick_closed")
        place = {s: i for i, s in enumerate(tick.order)}
        held = sorted(self._held, key=lambda h: (place[h["seat"]], h["k"]))
        counts = Counter(h["kind"] for h in held)
        try:
            self.resolve_tick(tick, held)
        except Exception as e:  # noqa: BLE001
            # Counted and logged, never swallowed silently
            self.handler_errors += 1
            self.log("resolve_error", None, error=f"{type(e).__name__}: {e}"[:500])
        n_present = sum(1 for s in self.seats if s in self._turn and s not in self.absent_now)
        rec = {
            "tick": tick.n,
            "label": tick.label,
            "acted": n_present,
            "absent": len(self.absent_now),
            "late": sum(1 for r in self.absent_now.values() if r.startswith("late")),
            "failed": sum(1 for r in self.absent_now.values() if r.startswith("failed")),
            "lost_for_good": len(self.lost_for_good),
            "no_turn": sum(
                1 for s in self.seats if s not in self._turn and s not in self.absent_now
            ),
            "held": dict(sorted(counts.items())),
            **self.tick_progress(),
        }
        self.series.append(rec)
        self.log("tick_end", None, **rec)
        self._held = []
        self._tick_closed = True
        if tick.n >= self.T:
            self.finished = True

    # ---- results
    def finish(self) -> dict[str, Any]:
        wm, wd = self.metrics()
        c = self.common
        core: dict[str, float] = {
            "n_seats": float(self.n),
            "ticks_run": float(len(self.series)),
            "agent_ticks_absent": float(len(self.absences)),
            "seats_ever_absent": float(len({a["seat"] for a in self.absences})),
            "agent_ticks_missed_after_loss": float(
                sum(max(0, len(self.series) - v["tick"]) for v in self.lost_for_good.values())
            ),
            "loss_share": (
                len(self.absences)
                + sum(max(0, len(self.series) - v["tick"]) for v in self.lost_for_good.values())
            )
            / max(1, self.n * max(1, len(self.series))),
            "seats_lost_for_good": float(len(self.lost_for_good)),
            "agent_ticks_late": float(
                sum(1 for a in self.absences if a["reason"].startswith("late"))
            ),
            "agent_ticks_failed": float(
                sum(1 for a in self.absences if a["reason"].startswith("failed"))
            ),
            "calls": float(c["calls"]),
            "handler_errors": float(self.handler_errors),
            "calls_after_the_cap": float(self._calls_after_cap),
            "screen_chars_max": float(self.screen_chars_max),
            "screen_chars_mean": self.screen_chars_sum / max(1, self.screens),
        }
        clash = set(core) & set(wm)
        if clash:
            raise ValueError(f"world metric names collide with the core's: {sorted(clash)}")
        details = {
            "meta": {
                "task": self.task,
                "arm": self.arm,
                "seed": self.seed,
                "n": self.n,
                "ticks": self.T,
                "features": self.features,
                "knobs": self.knobs,
                "labels": [t.label for t in self.ticks],
                "depts": {d: len(v) for d, v in self.depts.items()},
            },
            "series": self.series,
            "turn_end_reasons": dict(sorted(self.turn_end_reasons.items())),
            "calls_by_tool": {k[6:]: v for k, v in sorted(c.items()) if k.startswith("calls_")},
            "absences": {
                "by_tick": dict(sorted(Counter(a["tick"] for a in self.absences).items())),
                "by_reason": dict(
                    sorted(Counter(a["reason"].split(":")[0][:60] for a in self.absences).items())
                ),
                "first_40": sorted(self.absences, key=lambda a: (a["tick"], a["seat"]))[:40],
            },
            "world": wd,
        }
        return {"metrics": {**core, **{k: float(v) for k, v in wm.items()}}, "details": details}

    def dump(self) -> str:
        """The whole episode as JSON: every event, the people and the world's own state
        (dump_extra). Events are sorted by tick, seat order and call order, so the order in which
        seats happened to be sampled leaves no trace."""
        place_cache: dict[int, dict[str, int]] = {}

        def key(e: dict[str, Any]) -> tuple[int, int, int, int]:
            tk = e["tick"]
            if tk not in place_cache:
                place_cache[tk] = (
                    {s: i for i, s in enumerate(self.ticks[tk - 1].order)}
                    if 1 <= tk <= self.T
                    else {}
                )
            phase = (
                0
                if e["kind"] == "tick_start" and e["seat"] is None
                else 2
                if e["seat"] is None
                else 1
            )
            return (tk, phase, place_cache[tk].get(e["seat"], -1), e["k"])

        def plain(o: Any) -> Any:
            return sorted(o) if isinstance(o, (set, frozenset)) else str(o)

        out = self.finish()
        # "scripted" is always empty (no seat is played by code); kept so that world files match the
        # post's runs
        return json.dumps(
            {
                "out": out,
                "events": sorted(self.events, key=key),
                "people": {s: {"team": p.team, "dept": p.dept} for s, p in self.people.items()},
                "scripted": {},
                "extra": self.dump_extra(),
            },
            ensure_ascii=False,
            default=plain,
        )
