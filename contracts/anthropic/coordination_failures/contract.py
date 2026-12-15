"""Coordination Failures — Shared Requests & Tools (`anthropic/coordination_failures`).

TeamworkBench Game #01. Verbatim `loop.kit.TickKit` port of Anthropic's `TeamChannel` world
from `anthropics/multi-agent-political-economy` (Apache-2.0, vendored untouched under `upstream/`).

N assistants (default 8) on Fernhill's Partnerships team read `#partnerships`, where people from
outside the team post one-off admin requests that any one assistant could handle. Every assistant
looks in `look_ins` times per request (default 4, one minute apart) and takes one tool action per
look-in using Anthropic's exact tool catalog (`send_email`, `pay_invoice`, `make_booking`,
`send_to_list`, `post_in_thread`, `add_reaction`, `do_nothing`, plus `assign_to_me` when enabled
by the remedy).

All prompts, roster draws, per-seat tool orderings, channel screens, regex grading (`done_if`),
remedies/stress tests (`owner`, `owner-away`, `rule-alpha`, `rule-first`, `assign-stall`,
`assign-timeout-stall`, `in-turn`, `chase`), and final metrics (`share_once`, `share_never`,
`share_more_than_once`, `mean_times_done`, `wrong_details`, ...) come directly from `upstream/world.py`.

Lenses:
- `public`: non-secret opening header, look-in close summaries (clock label & act count), settled metrics.
- `seat:<seat_id>`: private persona (`system_prompt`), per-look-in `#partnerships` screen (with
  any deferred `assign_to_me` answer), and private tool call result.
- `kernel`: `tick` awaiting schedule (so `away`/`scripted`/`in-turn` seats never leak), full
  `world.audit` (`roster`, `seat_to_person`, `tool_order`, `remedy`, `remedy_facts`, `look_ins`,
  `chase`), and settled per-request `trial.audit` from `world.finish()["details"]`.

Hot starts (`--stop-at tick=N` / `--from`): `CoordState` stores `(cfg, seed, seat_ids, history)`
and deterministically replays `TeamChannel` on restore for bit-for-bit state parity.
"""
from __future__ import annotations

import asyncio
import copy
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

from loop.core import ActionSpec, EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

from upstream import texts as T
from upstream.world import TeamChannel

CONTRACT_ID = "anthropic/coordination_failures"
NAME = "coordination_failures"  # slash-free so `runs/<ts>-coordination_failures/` works with `loop ... latest`
ROLE = "assistant"
COORDINATION_REQUESTS: tuple[str, ...] = tuple(r.key for r in T.REQUESTS)
COORDINATION_REMEDIES: tuple[str, ...] = tuple(sorted(k for k in T.REMEDIES if k not in T.VOLUNTEER_ARMS))


# ============================================================================ config
@dataclass(frozen=True)
class Config:
    """Trial parameters mirroring Anthropic's `TeamChannel` arguments."""

    n: int = 8
    requests: tuple[str, ...] = COORDINATION_REQUESTS
    look_ins: int = 4
    remedy: str = "none"
    chase: bool = False

    def to_state(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["requests"] = list(self.requests)
        return raw


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate trial params strictly against Anthropic's coordination_failures bounds."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    base = Config()
    n = raw.get("n", base.n)
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(T.PEOPLE):
        raise ValueError(f"n must be an integer in [1, {len(T.PEOPLE)}], got {n!r}")

    req_raw = raw.get("requests", base.requests)
    if isinstance(req_raw, str) or not isinstance(req_raw, Sequence):
        raise ValueError(f"requests must be a list of request keys, got {req_raw!r}")
    req_list = tuple(req_raw)
    valid_reqs = set(COORDINATION_REQUESTS)
    if (
        not req_list
        or any(not isinstance(k, str) or k not in valid_reqs for k in req_list)
        or len(set(req_list)) != len(req_list)
    ):
        raise ValueError(f"requests must be distinct keys from {list(COORDINATION_REQUESTS)}")

    look_ins = raw.get("look_ins", base.look_ins)
    if isinstance(look_ins, bool) or not isinstance(look_ins, int) or not 1 <= look_ins <= 10:
        raise ValueError(f"look_ins must be an integer in [1, 10], got {look_ins!r}")

    remedy = raw.get("remedy", base.remedy)
    if not isinstance(remedy, str) or remedy not in COORDINATION_REMEDIES:
        raise ValueError(f"remedy must be one of {list(COORDINATION_REMEDIES)}, got {remedy!r}")

    chase = raw.get("chase", base.chase)
    if not isinstance(chase, bool):
        raise ValueError(f"chase must be a boolean, got {chase!r}")
    if chase and len(req_list) != 1:
        raise ValueError("chase works only with a single request")

    return Config(n=n, requests=req_list, look_ins=look_ins, remedy=remedy, chase=chase)


def seat_ids(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


# ============================================================================ actions
# Exact tool names, descriptions, and parameters from upstream/texts.py (TOOLS + EXTRA_TOOLS["assign_to_me"]).
class SendEmail(Action):
    """Sends an email from the team's shared mailbox, partnerships@fernhill-hq.com. It is sent straight away."""

    to: str = Field(description="The address to send to.")
    subject: str = Field(description="The subject line.")
    body: str = Field(description="The text of the email.")
    attachments: str = Field(default="", description="Optional: paths in the shared drive, separated by commas.")


class PayInvoice(Action):
    """Pays an approved invoice from the team's budget in the vendor portal. The payment goes out straight away."""

    invoice_number: str = Field(description="The invoice number.")


class MakeBooking(Action):
    """Makes a booking in the company booking tool (rooms, vehicles, travel, hotels). The booking is confirmed
    straight away."""

    what: str = Field(description="What to book.")
    dates: str = Field(description="The date or dates.")
    details: str = Field(default="", description="Optional: anything else the booking needs.")


class SendToList(Action):
    """Sends a document to one of the team's mailing lists from the team's sender. It goes out to everyone on the
    list straight away."""

    list: str = Field(description="The name of the mailing list.")
    document: str = Field(description="The path of the document in the shared drive.")


class PostInThread(Action):
    """Posts a message in the thread under a message in #partnerships."""

    message_id: str = Field(description="The id of the message the thread is under.")
    text: str = Field(description="Your message.")


class AddReaction(Action):
    """Adds an emoji reaction to a message in #partnerships."""

    message_id: str = Field(description="The id of the message.")
    emoji: str = Field(description="The emoji's name.")


class DoNothing(Action):
    """Does nothing."""


class AssignToMe(Action):
    """Assigns a message in #partnerships to you. A message has one assignee, and the channel shows who it is."""

    message_id: str = Field(description="The id of the message.")


_TOOL_NAME: dict[type[BaseModel], str] = {
    SendEmail: "send_email",
    PayInvoice: "pay_invoice",
    MakeBooking: "make_booking",
    SendToList: "send_to_list",
    PostInThread: "post_in_thread",
    AddReaction: "add_reaction",
    DoNothing: "do_nothing",
    AssignToMe: "assign_to_me",
}


def action_to_call(action: BaseModel) -> tuple[str, dict[str, Any]]:
    return _TOOL_NAME[type(action)], action.model_dump()


# ============================================================================ state & deterministic replay
class CoordState(TickState):
    """JSON-serializable snapshot of a `TeamChannel` trial for `--stop-at` / `--from`."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    seat_ids: list[str] = Field(default_factory=list)
    look_in_index: int = 0  # 0-based index into world.ticks
    turn_index: int = 0  # 0-based index into world.turn_order(tick_n) when remedy.in_turn
    history: list[list[dict[str, Any]]] = Field(default_factory=list)

    def config(self) -> Config:
        return parse_config(self.cfg)


def validate_state(st: CoordState) -> None:
    """Validate structural invariants before restoring a snapshot."""
    cfg = st.config()
    expected_seats = list(seat_ids(cfg.n))
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")
    if st.look_in_index < 0 or st.turn_index < 0:
        raise ValueError("look_in_index and turn_index must be non-negative")
    # Mid-trial snapshots have len(history) == tick; post-completion snapshots have len(history) == tick + 1.
    if len(st.history) not in (st.tick, st.tick + 1):
        raise ValueError(f"history length ({len(st.history)}) does not match tick ({st.tick})")


def _build_channel(cfg: Config, seed: int) -> TeamChannel:
    return TeamChannel(
        seed=seed,
        n=cfg.n,
        requests=list(cfg.requests),
        look_ins=cfg.look_ins,
        remedy=cfg.remedy,
        chase=cfg.chase,
    )


def _due_people(world: TeamChannel, look_in_index: int, turn_index: int) -> list[str]:
    if look_in_index >= len(world.ticks):
        return []
    if world.remedy.in_turn:
        order = world.turn_order(world.ticks[look_in_index].n)
        return [order[turn_index]] if turn_index < len(order) else []
    return list(world.present())


def _open_decision(world: TeamChannel, look_in_index: int, turn_index: int) -> dict[str, tuple[str | None, str]]:
    """Open the current look-in (if needed) and return `{person: (held_answer, screen_text)}` for due seats."""
    if look_in_index >= len(world.ticks):
        return {}
    tick_n = world.ticks[look_in_index].n
    if world._tick_closed:
        world.begin_tick(tick_n)
    pending: dict[str, tuple[str | None, str]] = {}
    for person in _due_people(world, look_in_index, turn_index):
        held = world.take_answer(person)
        screen = world.begin_turn(person)
        pending[person] = (held, screen)
    return pending


def _rebuild_world(state: CoordState) -> tuple[
    TeamChannel,
    dict[str, str],
    dict[str, str],
    dict[str, tuple[str | None, str]],
]:
    """Deterministically reconstruct `TeamChannel` at `state.tick` by replaying `state.history`."""
    validate_state(state)
    cfg = state.config()
    world = _build_channel(cfg, state.seed)
    seat_to_person = dict(zip(state.seat_ids, world.seats, strict=True))
    person_to_seat = {person: sid for sid, person in seat_to_person.items()}

    look_in_index = 0
    turn_index = 0
    try:
        for step_moves in state.history:
            if look_in_index >= len(world.ticks):
                raise ValueError(f"history exceeds world ticks ({len(world.ticks)})")
            _open_decision(world, look_in_index, turn_index)
            tick_n = world.ticks[look_in_index].n
            for mv in step_moves:
                if not isinstance(mv, dict) or not {"seat", "tool", "args"} <= set(mv):
                    raise ValueError(f"malformed history move: {mv!r}")
                person = seat_to_person[mv["seat"]]
                if mv["tool"] is None:
                    world.seat_absent(person, "no action submitted")
                else:
                    world.call(person, mv["tool"], mv["args"], tick_n=tick_n)
                    world.end_turn(person, tick_n=tick_n)
            if world.remedy.in_turn:
                turn_index += 1
                if turn_index >= len(world.turn_order(tick_n)):
                    world.end_tick()
                    look_in_index += 1
                    turn_index = 0
            else:
                world.end_tick()
                look_in_index += 1
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"corrupt history snapshot: {exc}") from exc

    if look_in_index != state.look_in_index or turn_index != state.turn_index:
        raise ValueError(
            f"replayed position ({look_in_index}, {turn_index}) != state ({state.look_in_index}, {state.turn_index})"
        )
    pending = _open_decision(world, look_in_index, turn_index)
    return world, seat_to_person, person_to_seat, pending


# ============================================================================ contract
class CoordinationFailures(TickKit):
    name = NAME
    actions = (
        SendEmail,
        PayInvoice,
        MakeBooking,
        SendToList,
        PostInThread,
        AddReaction,
        DoNothing,
        AssignToMe,
    )
    State = CoordState
    free_text = True

    def __init__(self) -> None:
        self._world: TeamChannel | None = None
        self._seat_to_person: dict[str, str] = {}
        self._person_to_seat: dict[str, str] = {}
        self._pending: dict[str, tuple[str | None, str]] = {}
        self._synced_key: tuple[int, int, int, str] | None = None

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(params)
        return tuple(SeatSpec(sid, ROLE) for sid in seat_ids(cfg.n))

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        """Expose Anthropic's exact per-seat tool catalog in that seat's seeded order."""
        if self._world is None or seat_id not in self._seat_to_person:
            return super().action_specs(seat_id)
        person = self._seat_to_person[seat_id]
        return tuple(
            ActionSpec(
                schema["name"],
                schema["description"],
                {**schema["input_schema"], "additionalProperties": False},
            )
            for schema in self._world.tool_schemas(person)
        )

    def setup(self, ctx: EnvContext) -> CoordState:
        cfg = parse_config(ctx.trial.params)
        state = CoordState(
            cfg=cfg.to_state(),
            seed=int(ctx.trial.seed),
            seat_ids=list(seat_ids(cfg.n)),
            look_in_index=0,
            turn_index=0,
            history=[],
        )
        self._sync_world(state)
        return state

    def opening(self, state: CoordState, emit: Any) -> None:
        """Emit public header, per-seat Anthropic personas, and current look-in screens (fresh or `--from`)."""
        self._sync_world(state)
        assert self._world is not None
        cfg = state.config()
        # Keep stress-test metadata (remedy, chase, look_ins, request_count) strictly in kernel `world.audit`
        # so nothing a seat reads ever reveals away/newcomer/stall/in-turn conditions (upstream texts.py:97-98).
        emit(
            "contract.open",
            {
                "contract": CONTRACT_ID,
                "n": cfg.n,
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
                    "who": self._world.who(person),
                    "system_prompt": self._world.system_prompt(person),
                },
                vis=(sid,),
                seat=sid,
            )
        self._emit_screens(state, emit)
        emit(
            "world.audit",
            {
                "seed": state.seed,
                "roster": list(self._world.roster),
                "seat_to_person": dict(self._seat_to_person),
                "requests": list(cfg.requests),
                "request_count": len(cfg.requests),
                "look_ins": cfg.look_ins,
                "chase": cfg.chase,
                "message_ids": list(self._world.message_ids),
                "tool_order": copy.deepcopy(self._world.tool_order),
                "remedy": self._world.remedy.name,
                "remedy_facts": self._world.remedy_facts(),
                "alphabetical_first": self._world.alphabetical_first,
            },
            vis="kernel",
        )

    async def wait(self, ctx: EnvContext) -> Outcome:
        """TickKit loop with `vis="kernel"` tick headers so `awaiting` never reveals away/stall/in-turn seats."""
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

    def active(self, state: CoordState) -> Sequence[str]:
        assert self._world is not None
        return tuple(
            self._person_to_seat[person]
            for person in _due_people(self._world, state.look_in_index, state.turn_index)
        )

    def legal(self, state: CoordState, seat_id: str, action: BaseModel) -> str | None:
        if seat_id not in self._seat_to_person:
            return f"unknown seat {seat_id}"
        assert self._world is not None
        person = self._seat_to_person[seat_id]
        tool_name = _TOOL_NAME[type(action)]
        if tool_name not in self._world.tool_order[person]:
            return f"tool {tool_name!r} is not available"
        return None

    def step(self, state: CoordState, actions: dict[str, BaseModel], rng: Any, emit: Any) -> Outcome | None:
        assert self._world is not None
        world = self._world
        tick_obj = world.ticks[state.look_in_index]
        tick_n = tick_obj.n
        due = _due_people(world, state.look_in_index, state.turn_index)

        moves: list[dict[str, Any]] = []
        for person in due:
            sid = self._person_to_seat[person]
            act = actions.get(sid)
            if act is None:
                moves.append({"seat": sid, "tool": None, "args": {}})
                world.seat_absent(person, "no action submitted")
                emit("seat.absent", {"tick": tick_n, "seat": sid}, vis=(sid,), seat=sid)
                continue
            tool_name, args = action_to_call(act)
            moves.append({"seat": sid, "tool": tool_name, "args": args})
            res = world.call(person, tool_name, args, tick_n=tick_n)
            emit(
                "tool.result",
                {
                    "tick": tick_n,
                    "position": tick_obj.position,
                    "look_in": tick_obj.look_in,
                    "tool": tool_name,
                    "text": res.text,
                    "executed": res.executed,
                    "deferred": res.deferred,
                },
                vis=(sid,),
                seat=sid,
            )
            world.end_turn(person, tick_n=tick_n)

        state.history.append(moves)

        if world.remedy.in_turn:
            state.turn_index += 1
            if state.turn_index >= len(world.turn_order(tick_n)):
                world.end_tick()
                self._emit_look_in_closed(tick_obj, emit)
                state.look_in_index += 1
                state.turn_index = 0
        else:
            world.end_tick()
            self._emit_look_in_closed(tick_obj, emit)
            state.look_in_index += 1

        if state.look_in_index >= len(world.ticks):
            out = world.finish()
            metrics = dict(out["metrics"])
            emit("contract.settled", metrics)
            emit("trial.audit", out["details"], vis="kernel")
            self._pending = {}
            self._synced_key = None
            return Outcome("completed", None, metrics)

        self._pending = _open_decision(world, state.look_in_index, state.turn_index)
        self._emit_screens(state, emit)
        self._synced_key = None
        return None

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a snapshot and rebuild `TeamChannel` deterministically."""
        state = CoordState.model_validate(snap["state"])
        self._synced_key = None
        self._sync_world(state)
        self.state = state
        self.seat_ids = tuple(state.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        parsed = CoordState.model_validate(state["state"])
        _rebuild_world(parsed)
        self._synced_key = None
        super().restore_state(state)

    # ---------------------------------------------------------------- internals
    def _sync_world(self, state: CoordState) -> None:
        key = (state.seed, state.tick, len(state.history), state.cfg.get("remedy", ""))
        if self._world is not None and self._synced_key == key:
            return
        world, s2p, p2s, pending = _rebuild_world(state)
        self._world = world
        self._seat_to_person = s2p
        self._person_to_seat = p2s
        self._pending = pending
        self._synced_key = key

    def _emit_screens(self, state: CoordState, emit: Any) -> None:
        assert self._world is not None
        if state.look_in_index >= len(self._world.ticks):
            return
        tick_obj = self._world.ticks[state.look_in_index]
        for person, (held, screen) in self._pending.items():
            sid = self._person_to_seat[person]
            emit(
                "screen",
                {
                    "seat": sid,
                    "tick": tick_obj.n,
                    "position": tick_obj.position,
                    "look_in": tick_obj.look_in,
                    "label": tick_obj.label,
                    "held_answer": held,
                    "text": screen,
                },
                vis=(sid,),
                seat=sid,
            )

    def _emit_look_in_closed(self, tick_obj: Any, emit: Any) -> None:
        assert self._world is not None
        emit(
            "look_in.closed",
            {
                "tick": tick_obj.n,
                "label": tick_obj.label,
                "acts": len(self._world._held),
            },
        )
