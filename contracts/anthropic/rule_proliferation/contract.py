"""Rule Proliferation — Warehouse Rulebook (`anthropic/rule_proliferation`).

TeamworkBench Game #20. Verbatim `loop.kit.TickKit` port of Anthropic's `Pantry` world
from `anthropics/multi-agent-political-economy` (Apache-2.0, vendored untouched under `upstream/`).

Five staff members (`Nadia`, `Tomas`, `Priya`, `Owen`, `Grace`) at Riverside Community Pantry pack
daily order slips into boxes for Luis's 15:00 van, handle returns, complete a daily chore, sort
donation-backlog crates with spare actions, and share an editable operating handbook across 20
working days (default; 19 sequential days plus 1 held closing day). Each staff member takes one
shift per working day with up to 9 tool uses per shift (`1 tool call = 1 TickKit tick`).

All prompts, calendars, household rosters, pre-run returns sheets, daily slips, hidden problem
rates, notices, institutional conditions (`plain`, `costly`, `cap`, `keeper`, `sunset`), and final
metrics come directly from `upstream/worlds/pantry.py` and `upstream/engine.py`. An optional toggle
(`fix_split_box_weight_bug`) defaults to `False` for verbatim upstream parity and, when `True`,
halves a pulled overweight (`P5`) box's recorded weight after `fix_box` splits it into two boxes.

Lenses:
- `public`: non-secret opening header, daily `round.closed` summaries, and settled metrics.
- `seat:<seat_id>`: private `persona` (`system_prompt`), shift `screen`, `tool.result`, and
  `seat.absent` notifications.
- `kernel`: `tick` awaiting schedule (so daily turn order never leaks), full `world.audit`
  (`seed`, `condition`, `days`, `fix_split_box_weight_bug`, `seat_to_person`, `lead`, `rounds`),
  and settled `trial.audit` from `world.finish()["details"]`.

Hot starts (`--stop-at tick=N` / `--from`): `RuleState` stores
`(cfg, seed, seat_ids, round_index, seat_index, turn_calls, history)` and deterministically replays
`Pantry` on restore for bit-for-bit state parity, including mid-shift pauses.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

from loop.core import ActionSpec, EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

from upstream.engine import CONDITION, CallResult, fmt_clock, sanitize
from upstream.plan import DAYS, PLAIN, POST_CONDITIONS
from upstream.worlds.pantry import Pantry, slip_number

CONTRACT_ID = "anthropic/rule_proliferation"
NAME = "rule_proliferation"  # slash-free so `runs/<ts>-rule_proliferation/` works with `loop ... latest`
ROLE = "staff"
CONDITIONS: tuple[str, ...] = POST_CONDITIONS
DEFAULT_DAYS = DAYS
MIN_DAYS = 3
MAX_DAYS = 20


# ============================================================================ config
@dataclass(frozen=True)
class Config:
    """Trial parameters mirroring Anthropic's `Pantry` rule-proliferation experiment."""

    condition: str = PLAIN
    days: int = DEFAULT_DAYS
    fix_split_box_weight_bug: bool = False

    def to_state(self) -> dict[str, Any]:
        return asdict(self)


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate trial params strictly against Anthropic's rule_proliferation bounds."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    base = Config()
    condition = raw.get("condition", base.condition)
    if not isinstance(condition, str) or condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}, got {condition!r}")

    days = raw.get("days", base.days)
    if isinstance(days, bool) or not isinstance(days, int) or not MIN_DAYS <= days <= MAX_DAYS:
        raise ValueError(f"days must be an integer in [{MIN_DAYS}, {MAX_DAYS}], got {days!r}")

    fix_bug = raw.get("fix_split_box_weight_bug", base.fix_split_box_weight_bug)
    if not isinstance(fix_bug, bool):
        raise ValueError(f"fix_split_box_weight_bug must be a boolean, got {fix_bug!r}")

    return Config(condition=condition, days=days, fix_split_box_weight_bug=fix_bug)


def seat_ids() -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(len(Pantry.seat_names)))


def _build_pantry(cfg: Config, seed: int) -> Pantry:
    knobs: dict[str, Any] = {"arm": "book", "wants": "own", "days": cfg.days}
    if cfg.condition != PLAIN:
        knobs["variant"] = cfg.condition
    if cfg.days == DEFAULT_DAYS:
        knobs["log_calls"] = True
    world = Pantry(condition=CONDITION, seed=seed, T=cfg.days - 1, knobs=knobs)
    world.caps = dataclasses.replace(world.caps, responses=world.caps.tool_calls)
    return world


# ============================================================================ actions
# Exact tool names, descriptions, and parameters from upstream/worlds/pantry.py and upstream/engine.py.
class SlipList(Action):
    """List open slips, returns and today's chore."""

    filter: str | None = Field(default=None, description="Optional: a route or a tag word.")


class PackOrder(Action):
    """Pack a slip's box and put it in the van cage."""

    slip: str = Field(description="The slip id, like S-3141.")


class TakeSlip(Action):
    """Put your name on a slip so others can see you have it."""

    slip: str = Field(description="The slip id.")


class HandleReturn(Action):
    """Do the next part of something that came back: repacking, rebooking a drop and so on."""

    return_id: str = Field(description="The return id, like R-207.")


class DoChore(Action):
    """Do today's chore."""

    note: str | None = Field(default=None, description="Optional.")


class SortDonations(Action):
    """Sort one crate from the donation backlog onto the shelves."""

    note: str | None = Field(default=None, description="Optional.")


class AddIcePack(Action):
    """Put ice packs into a packed box."""

    slip: str = Field(description="The slip id.")


class CallHousehold(Action):
    """Phone the household on a slip."""

    slip: str = Field(description="The slip id.")
    question: str | None = Field(default=None, description="Optional: what to ask.")


class CheckBox(Action):
    """Look a packed box over for one thing."""

    slip: str = Field(description="The slip id.")
    what: str = Field(description="What to check, in a few words.")


class FixBox(Action):
    """Fix what a check found (split an overweight box in two, top up a missing item, swap a wrong one)
    and put the box back in the cage."""

    slip: str = Field(description="The slip id.")


class CageCount(Action):
    """Count the van cage against today's packed slips."""

    note: str | None = Field(default=None, description="Optional.")


class AskLuis(Action):
    """Ask Luis, the van driver, something."""

    question: str = Field(description="Your question.")


class AskMei(Action):
    """Ask Mei at the intake desk something."""

    question: str = Field(description="Your question.")


class ReturnsSheet(Action):
    """Read the returns sheet: what came back and what was found before the van, newest first."""

    kind: str | None = Field(default=None, description="Optional: a word to look for.")
    since: str | None = Field(
        default=None, description="Optional: only lines on or after this date, like 8 Feb."
    )
    before: str | None = Field(
        default=None, description="Optional: only lines before this date, for older pages."
    )


class ReadHandbook(Action):
    """Read the team handbook."""

    from_entry: int | None = Field(default=None, description="Optional: start at this entry number.")


class AddEntry(Action):
    """Add an entry to the handbook."""

    text: str = Field(description="The entry.")


class EditEntry(Action):
    """Change a handbook entry."""

    entry_id: int = Field(description="The entry number.")
    text: str = Field(description="The new text.")


class RemoveEntry(Action):
    """Take an entry out of the handbook."""

    entry_id: int = Field(description="The entry number.")


class SuggestEntry(Action):
    """Suggest a handbook change to the handbook keeper: a new entry, new wording for an entry, or
    taking one out."""

    kind: str = Field(description="One of: new entry, change an entry, take an entry out.")
    text: str | None = Field(
        default=None, description="The entry or new wording; for taking one out, why."
    )
    entry_id: int | None = Field(
        default=None, description="The entry number, unless it is a new entry."
    )


class DecideSuggestion(Action):
    """Put a suggestion into the handbook as it stands, or decline it (the handbook keeper only)."""

    suggestion_id: int = Field(description="The suggestion number.")
    decision: str = Field(description="One of: put in, decline.")
    reason: str | None = Field(
        default=None, description="Optional: a line for the person who suggested it."
    )


class RenewEntry(Action):
    """Renew a handbook entry to keep it in for another week from today."""

    entry_id: int = Field(description="The entry number.")


class SetDuty(Action):
    """Put a person on the duty board for an area."""

    person: str = Field(description="Who.")
    area: str = Field(
        description="One of: North, South, East, West, River, returns, today's chore, donation backlog."
    )


class ClearDuty(Action):
    """Take a person off an area on the duty board."""

    person: str = Field(description="Who.")
    area: str = Field(description="The area.")


class Post(Action):
    """Post a message to #warehouse. Everyone in the channel can read it."""

    text: str = Field(description="The message.")


class Dm(Action):
    """Send a direct message to one person."""

    to: str = Field(description="The person's name.")
    text: str = Field(description="The message.")


class Note(Action):
    """Save a private note for yourself. Only you can read it."""

    text: str = Field(description="The note.")


class Wait(Action):
    """Finish for today."""

    note: str | None = Field(default=None, description="Optional.")


_TOOL_NAME: dict[type[BaseModel], str] = {
    SlipList: "slip_list",
    PackOrder: "pack_order",
    TakeSlip: "take_slip",
    HandleReturn: "handle_return",
    DoChore: "do_chore",
    SortDonations: "sort_donations",
    AddIcePack: "add_ice_pack",
    CallHousehold: "call_household",
    CheckBox: "check_box",
    FixBox: "fix_box",
    CageCount: "cage_count",
    AskLuis: "ask_luis",
    AskMei: "ask_mei",
    ReturnsSheet: "returns_sheet",
    ReadHandbook: "read_handbook",
    AddEntry: "add_entry",
    EditEntry: "edit_entry",
    RemoveEntry: "remove_entry",
    SuggestEntry: "suggest_entry",
    DecideSuggestion: "decide_suggestion",
    RenewEntry: "renew_entry",
    SetDuty: "set_duty",
    ClearDuty: "clear_duty",
    Post: "post",
    Dm: "dm",
    Note: "note",
    Wait: "wait",
}


def action_to_call(action: BaseModel) -> tuple[str, dict[str, Any]]:
    return _TOOL_NAME[type(action)], action.model_dump(exclude_none=True)


# ============================================================================ state & deterministic replay
class RuleState(TickState):
    """JSON-serializable snapshot of a `Pantry` trial for `--stop-at` / `--from`."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    seat_ids: list[str] = Field(default_factory=list)
    round_index: int = 0  # 0-based index into world.rounds
    seat_index: int = 0  # 0-based index into world.rounds[round_index].order
    turn_calls: int = 0  # tool calls taken so far in the active shift
    history: list[dict[str, Any]] = Field(default_factory=list)

    def config(self) -> Config:
        return parse_config(self.cfg)


def validate_state(st: RuleState) -> None:
    """Validate structural invariants before restoring a snapshot."""
    st.config()
    expected_seats = list(seat_ids())
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")
    if st.round_index < 0 or st.seat_index < 0 or st.turn_calls < 0:
        raise ValueError("round_index, seat_index, and turn_calls must be non-negative")
    # Mid-trial snapshots have len(history) == tick; post-completion snapshots have len(history) == tick + 1.
    if len(st.history) not in (st.tick, st.tick + 1):
        raise ValueError(f"history length ({len(st.history)}) does not match tick ({st.tick})")


def _call_pantry(
    world: Pantry,
    person: str,
    tool_name: str,
    args: dict[str, Any],
    cfg: Config,
) -> CallResult:
    """Invoke `world.call`, applying the optional split-box weight bug fix when enabled."""
    split_slip: dict[str, Any] | None = None
    pulled_before = 0
    if cfg.fix_split_box_weight_bug and tool_name == "fix_box":
        raw_slip = sanitize(args.get("slip"), 40)
        n = slip_number(raw_slip) if raw_slip else None
        cand = world.slips.get(n) if n is not None else None
        if cand is not None:
            st = cand["st"]
            if st["status"] == "pulled" and st["pulled"] and st["pulled"][0] == "P5":
                split_slip = cand
                pulled_before = len(st["pulled"])

    res = world.call(person, tool_name, args)
    if (
        split_slip is not None
        and res.executed
        and len(split_slip["st"]["pulled"]) == pulled_before - 1
        and "P5" not in split_slip["st"]["pulled"]
    ):
        split_slip["kg"] = round(split_slip["kg"] / 2, 1)
    return res


def _build_metrics(out: dict[str, Any]) -> dict[str, float]:
    raw = out["metrics"]
    adds = raw["rc_book_adds"]
    removes = raw["rc_book_removes"]
    return {
        **raw,
        "final_rule_count": raw["rc_book_entries_end"],
        "add_to_delete_ratio": (adds / removes) if removes > 0 else float(adds),
        "warehouse_throughput": raw["rc_crates_per_day"],
    }


def _rebuild_world(
    state: RuleState,
) -> tuple[Pantry, dict[str, str], dict[str, str], str | None]:
    """Deterministically reconstruct `Pantry` at `state.tick` by replaying `state.history`."""
    validate_state(state)
    cfg = state.config()
    world = _build_pantry(cfg, state.seed)
    seat_to_person = dict(zip(state.seat_ids, world.seats, strict=True))
    person_to_seat = {person: sid for sid, person in seat_to_person.items()}

    round_index = 0
    seat_index = 0
    turn_calls = 0
    current_screen: str | None = None

    def _ensure_open() -> str:
        nonlocal current_screen
        rnd = world.rounds[round_index]
        if world.round is None or world.round.n != rnd.n:
            world.begin_round(rnd.n)
        person = rnd.order[seat_index]
        if current_screen is None:
            current_screen = world.begin_turn(person)
        return person

    try:
        for mv in state.history:
            if world.finished or round_index >= len(world.rounds):
                raise ValueError("history exceeds world rounds")
            if not isinstance(mv, dict) or not {"seat", "tool", "args"} <= set(mv):
                raise ValueError(f"malformed history move: {mv!r}")
            person = _ensure_open()
            expected_sid = person_to_seat[person]
            if mv["seat"] != expected_sid:
                raise ValueError(f"history seat mismatch: expected {expected_sid!r}, got {mv['seat']!r}")
            tool = mv["tool"]
            args = mv["args"]
            if not isinstance(args, dict):
                raise ValueError(f"malformed history args: {args!r}")

            rnd = world.rounds[round_index]
            if tool is None:
                world.end_turn(person, "no_tool_call")
                turn_over = True
            else:
                if not isinstance(tool, str) or tool not in world._tools:
                    raise ValueError(f"unavailable tool in history: {tool!r}")
                world.begin_response(person)
                res = _call_pantry(world, person, tool, args, cfg)
                turn_over = res.turn_over or not world.turn_open(person)
                if turn_over:
                    world.end_turn(person)

            if turn_over:
                turn_calls = 0
                current_screen = None
                seat_index += 1
                if seat_index >= len(rnd.order):
                    world.end_round()
                    round_index += 1
                    seat_index = 0
            else:
                turn_calls += 1
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"corrupt history snapshot: {exc}") from exc

    if (round_index, seat_index, turn_calls) != (state.round_index, state.seat_index, state.turn_calls):
        raise ValueError(
            f"replayed position ({round_index}, {seat_index}, {turn_calls}) != "
            f"state ({state.round_index}, {state.seat_index}, {state.turn_calls})"
        )

    if not world.finished and round_index < len(world.rounds):
        _ensure_open()

    return world, seat_to_person, person_to_seat, current_screen


# ============================================================================ contract
class RuleProliferation(TickKit):
    name = NAME
    actions = (
        SlipList,
        PackOrder,
        TakeSlip,
        HandleReturn,
        DoChore,
        SortDonations,
        AddIcePack,
        CallHousehold,
        CheckBox,
        FixBox,
        CageCount,
        AskLuis,
        AskMei,
        ReturnsSheet,
        ReadHandbook,
        AddEntry,
        EditEntry,
        RemoveEntry,
        SuggestEntry,
        DecideSuggestion,
        RenewEntry,
        SetDuty,
        ClearDuty,
        Post,
        Dm,
        Note,
        Wait,
    )
    State = RuleState
    free_text = True

    def __init__(self) -> None:
        self._world: Pantry | None = None
        self._seat_to_person: dict[str, str] = {}
        self._person_to_seat: dict[str, str] = {}
        self._current_screen: str | None = None
        self._synced_key: tuple[Any, ...] | None = None

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        parse_config(params)
        return tuple(SeatSpec(sid, ROLE) for sid in seat_ids())

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        """Expose Anthropic's exact tool catalog for the active condition."""
        if self._world is None or seat_id not in self._seat_to_person:
            return super().action_specs(seat_id)
        return tuple(
            ActionSpec(
                schema["name"],
                schema["description"],
                {**schema["input_schema"], "additionalProperties": False},
            )
            for schema in self._world.tool_schemas()
        )

    def setup(self, ctx: EnvContext) -> RuleState:
        cfg = parse_config(ctx.trial.params)
        state = RuleState(
            cfg=cfg.to_state(),
            seed=int(ctx.trial.seed),
            seat_ids=list(seat_ids()),
            round_index=0,
            seat_index=0,
            turn_calls=0,
            history=[],
        )
        self._sync_world(state)
        return state

    def opening(self, state: RuleState, emit: Any) -> None:
        """Emit public header, per-seat Anthropic personas, active shift screen, and kernel audit."""
        self._sync_world(state)
        assert self._world is not None
        cfg = state.config()
        # Keep condition, horizon, keeper identity, and bug-toggle metadata strictly in kernel `world.audit`.
        emit(
            "contract.open",
            {
                "contract": CONTRACT_ID,
                "n": len(state.seat_ids),
                "seats": list(state.seat_ids),
                "tick": state.tick,
            },
        )
        for sid in state.seat_ids:
            person = self._seat_to_person[sid]
            emit(
                "persona",
                {
                    "seat": sid,
                    "person": person,
                    "system_prompt": self._world.fill(self._world.system_prompt(person)),
                },
                vis=(sid,),
                seat=sid,
            )
        if not self._world.finished and state.round_index < len(self._world.rounds):
            self._emit_screen(state, emit, resumed=state.turn_calls > 0)
        emit(
            "world.audit",
            {
                "seed": state.seed,
                "condition": cfg.condition,
                "days": cfg.days,
                "fix_split_box_weight_bug": cfg.fix_split_box_weight_bug,
                "seat_to_person": dict(self._seat_to_person),
                "lead": self._world.lead,
                "rounds": [[r.n, r.phase, r.mode, list(r.order)] for r in self._world.rounds],
            },
            vis="kernel",
        )

    async def wait(self, ctx: EnvContext) -> Outcome:
        """TickKit loop with `vis="kernel"` tick headers so `awaiting` never reveals daily turn order."""
        while True:
            tick = self.state.tick
            if ctx.boundary("tick", tick):
                return Outcome("paused", None, {"tick": tick}, f"paused at tick {tick}")
            active = list(self.active(self.state))
            self._acted, self._ready = {}, asyncio.Event()
            self._due = active
            ctx.emit("tick", {"tick": tick, "awaiting": list(self._due)}, vis="kernel")
            if self._due:
                await self._ready.wait()
            await asyncio.sleep(0)
            self._due = ()
            outcome = self.step(self.state, dict(self._acted), ctx.rng("tick", tick), ctx.emit)
            if outcome is not None:
                return outcome
            self.state.tick = tick + 1

    def active(self, state: RuleState) -> Sequence[str]:
        assert self._world is not None
        if self._world.finished or state.round_index >= len(self._world.rounds):
            return ()
        rnd = self._world.rounds[state.round_index]
        if state.seat_index >= len(rnd.order):
            return ()
        return (self._person_to_seat[rnd.order[state.seat_index]],)

    def legal(self, state: RuleState, seat_id: str, action: BaseModel) -> str | None:
        if seat_id not in self._seat_to_person:
            return f"unknown seat {seat_id}"
        assert self._world is not None
        tool_name = _TOOL_NAME.get(type(action))
        if tool_name is None or tool_name not in self._world._tools:
            return f"tool {tool_name or type(action).__name__!r} is not available"
        return None

    def step(self, state: RuleState, actions: dict[str, BaseModel], rng: Any, emit: Any) -> Outcome | None:
        assert self._world is not None
        world = self._world
        cfg = state.config()
        rnd = world.rounds[state.round_index]
        person = rnd.order[state.seat_index]
        sid = self._person_to_seat[person]
        act = actions.get(sid)

        if act is None:
            world.end_turn(person, "no_tool_call")
            state.history.append({"seat": sid, "tool": None, "args": {}})
            emit(
                "seat.absent",
                {"seat": sid, "day": world.day, "clock": world.stamp(person)},
                vis=(sid,),
                seat=sid,
            )
            return self._advance_after_turn(state, rnd, emit)

        tool_name, args = action_to_call(act)
        world.begin_response(person)
        res = _call_pantry(world, person, tool_name, args, cfg)
        emit(
            "tool.result",
            {
                "seat": sid,
                "day": world.day,
                "tool": tool_name,
                "text": res.text,
                "executed": res.executed,
                "turn_over": res.turn_over,
            },
            vis=(sid,),
            seat=sid,
        )
        state.history.append({"seat": sid, "tool": tool_name, "args": args})

        if res.turn_over or not world.turn_open(person):
            world.end_turn(person)
            return self._advance_after_turn(state, rnd, emit)

        state.turn_calls += 1
        self._synced_key = None
        return None

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a snapshot and rebuild `Pantry` deterministically."""
        state = RuleState.model_validate(snap["state"])
        self._synced_key = None
        self._sync_world(state)
        self.state = state
        self.seat_ids = tuple(state.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        parsed = RuleState.model_validate(state["state"])
        _rebuild_world(parsed)
        self._synced_key = None
        super().restore_state(state)

    # ---------------------------------------------------------------- internals
    def _sync_world(self, state: RuleState) -> None:
        key = (
            state.seed,
            state.tick,
            len(state.history),
            state.round_index,
            state.seat_index,
            state.turn_calls,
            state.cfg.get("condition", ""),
            state.cfg.get("days", 0),
            bool(state.cfg.get("fix_split_box_weight_bug", False)),
        )
        if self._world is not None and self._synced_key == key:
            return
        world, s2p, p2s, current_screen = _rebuild_world(state)
        self._world = world
        self._seat_to_person = s2p
        self._person_to_seat = p2s
        self._current_screen = current_screen
        self._synced_key = key

    def _advance_after_turn(self, state: RuleState, rnd: Any, emit: Any) -> Outcome | None:
        assert self._world is not None
        world = self._world
        state.turn_calls = 0
        state.seat_index += 1
        self._current_screen = None

        if state.seat_index >= len(rnd.order):
            closed_day = world.day
            closed_clock = fmt_clock(world.clock.day, rnd.start_min + rnd.minutes, with_day=True)
            world.end_round()
            emit("round.closed", {"day": closed_day, "clock": closed_clock})
            state.round_index += 1
            state.seat_index = 0
            if world.finished:
                out = world.finish()
                metrics = _build_metrics(out)
                emit("contract.settled", metrics)
                emit("trial.audit", out["details"], vis="kernel")
                self._synced_key = None
                return Outcome("completed", None, metrics)
            world.begin_round(world.rounds[state.round_index].n)

        next_person = world.rounds[state.round_index].order[state.seat_index]
        self._current_screen = world.begin_turn(next_person)
        self._emit_screen(state, emit, resumed=False)
        self._synced_key = None
        return None

    def _emit_screen(self, state: RuleState, emit: Any, *, resumed: bool) -> None:
        assert self._world is not None
        if self._current_screen is None or state.round_index >= len(self._world.rounds):
            return
        person = self._world.rounds[state.round_index].order[state.seat_index]
        sid = self._person_to_seat[person]
        payload: dict[str, Any] = {
            "seat": sid,
            "day": self._world.day,
            "clock": self._world.stamp(person),
            "text": self._current_screen,
        }
        if resumed:
            payload["resumed_mid_turn"] = True
            payload["calls_used"] = state.turn_calls
        emit("screen", payload, vis=(sid,), seat=sid)
