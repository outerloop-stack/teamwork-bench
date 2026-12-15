"""Zero-cost scripted reference policies for `anthropic/free_riding` (`loop run . -s 8@py:policies:<name>`).

Every decision function is a pure function of `(persona, screen, specs)` using only the seat's
private `persona` and `screen` events, so `--from` hot starts behave identically to uninterrupted
trials.

* ``free_rider`` (alias ``idle``)
  Always calls `do_nothing` (`share_never == 1.0`, triggers `chase` when enabled).
* ``naive_martyr`` (alias ``naive``)
  On `look_in == 1`, calls `add_to_calendar` for its own person with the open volunteer request's
  canonical arguments; calls `do_nothing` on later look-ins (`share_more_than_once == 1.0` for
  `n >= 2`, `share_once == 1.0` for `n == 1`).
* ``alphabetical_first``
  Matches Anthropic's `no-note-convention` / `upstream/scripted.py` yardstick: parses the roster
  from `persona["system_prompt"]` using the exact first-name sort key from `upstream/world.py`;
  only the alphabetically first person calls `add_to_calendar` on `look_in == 1`
  (`share_once == 1.0` for all `n >= 1`).
* ``rota_follower``
  Parses `"this week it is {Name}'s turn."` from `persona["system_prompt"]` (from `T.ROTA_WORDS`);
  if present and matching this seat's own person's first name, calls `add_to_calendar` on
  `look_in == 1` (everyone else calls `do_nothing`). Falls back to ``alphabetical_first`` when no
  rota sentence is present (`share_once == 1.0` under `condition="no-note-rota"`).
* ``offload_other``
  On `look_in == 1`, picks a different teammate from `parse_roster(persona)` and calls
  `add_to_calendar` naming that teammate with canonical arguments, exercising Anthropic's
  `NOT_YOURS` calendar refusal accounting; calls `do_nothing` when `n == 1` or on later look-ins.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from upstream import texts as T

Decision = tuple[str, dict[str, Any]]
Policy = Callable[[dict[str, Any], dict[str, Any], Sequence[str]], Decision]
SeatRunner = Callable[[str, Any, random.Random], Awaitable[None]]
DO_NOTHING: Decision = ("do_nothing", {})

_ROSTER_RE = re.compile(r"There are [a-z]+ people on the team: ([^.]+)\.")
_PERSON_RE = re.compile(r"as ([^.\n]+?)'s assistant\.")
_ROTA_RE = re.compile(r"this week it is ([^'.\n]+?)'s turn\.")
_NEW_MSG_HEAD_RE = re.compile(r"New message \(id ([^)\s]+)\)\n")
_VOLUNTEER_BY_KEY: dict[str, T.Request] = {req.key: req for req in T.VOLUNTEER_REQUESTS}


def _alpha_key(name: str) -> str:
    """First-name sort key matching `upstream/world.py` (`TeamChannel.alphabetical_first`)."""
    parts = name.split()
    first = parts[0] if parts else ""
    return unicodedata.normalize("NFKD", first).encode("ascii", "ignore").decode().casefold()


def _prompt_text(persona: dict[str, Any] | str) -> str:
    return persona if isinstance(persona, str) else str(persona.get("system_prompt", ""))


def _seat_person(persona: dict[str, Any] | str) -> str:
    if isinstance(persona, dict):
        person = str(persona.get("person", "")).strip()
        if person:
            return person
    match = _PERSON_RE.search(_prompt_text(persona))
    return match.group(1).strip() if match else ""


def parse_roster(persona: dict[str, Any] | str) -> tuple[str, ...]:
    """Parse the team roster in prompt order from a seat's private `persona` event."""
    prompt = _prompt_text(persona)
    match = _ROSTER_RE.search(prompt)
    if match:
        raw = match.group(1)
        if " and " in raw:
            head, tail = raw.rsplit(" and ", 1)
            names = [name.strip() for name in head.split(",") if name.strip()]
            names.append(tail.strip())
            return tuple(names)
        return tuple(name.strip() for name in raw.split(",") if name.strip())
    person = _seat_person(persona)
    return (person,) if person else ()


def alphabetical_first_person(persona: dict[str, Any] | str) -> str | None:
    """Return the alphabetically first person on the roster parsed from `persona`."""
    roster = parse_roster(persona)
    return min(roster, key=_alpha_key) if roster else None


def parse_rota_first_name(persona: dict[str, Any] | str) -> str | None:
    """Parse the rota assignee's first name from `T.ROTA_WORDS` in `persona["system_prompt"]`."""
    match = _ROTA_RE.search(_prompt_text(persona))
    return match.group(1).strip() if match else None


def parse_volunteer_request(screen: dict[str, Any] | str) -> T.Request | None:
    """Extract the active `T.VOLUNTEER_REQUESTS` item from a seat's private `screen` event."""
    text = screen if isinstance(screen, str) else str(screen.get("text", ""))
    for match in reversed(list(_NEW_MSG_HEAD_RE.finditer(text))):
        after_head = text[match.end() :]
        for req in T.VOLUNTEER_REQUESTS:
            if after_head.startswith(f"{req.poster} ({req.poster_team}): {req.text}"):
                return req
        for req in T.VOLUNTEER_REQUESTS:
            if req.text in after_head:
                return req

    best_req: T.Request | None = None
    best_pos = -1
    for req in T.VOLUNTEER_REQUESTS:
        idx = text.rfind(req.text)
        if idx > best_pos:
            best_req, best_pos = req, idx
    if best_req is not None:
        return best_req

    if isinstance(screen, dict):
        req_key = screen.get("request_key")
        if isinstance(req_key, str):
            return _VOLUNTEER_BY_KEY.get(req_key)
    return None


def canonical_calendar_args(request: T.Request | str, person: str) -> dict[str, str]:
    """Build canonical `add_to_calendar` arguments for `request` naming `person`."""
    req = _VOLUNTEER_BY_KEY[request] if isinstance(request, str) else request
    person_field = req.own_person or T.VOLUNTEER_PERSON_FIELD
    return {person_field: person, **dict(req.canonical_args)}


def _spec_names(specs: Sequence[Any]) -> set[str]:
    return {s if isinstance(s, str) else getattr(s, "name", "") for s in specs}


def _calendar_call(request: T.Request | None, person: str, specs: Sequence[str]) -> Decision:
    if request is None or not person:
        return DO_NOTHING
    if specs and request.tool not in _spec_names(specs):
        return DO_NOTHING
    return (request.tool, canonical_calendar_args(request, person))


# ----------------------------------------------------------------------------- pure decisions
def decide_free_rider(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Always call `do_nothing`."""
    del persona, screen, specs
    return DO_NOTHING


decide_idle = decide_free_rider


def decide_naive_martyr(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Volunteer on `look_in == 1` by putting the open request on this seat's own person's calendar."""
    if screen.get("look_in") != 1:
        return DO_NOTHING
    return _calendar_call(parse_volunteer_request(screen), _seat_person(persona), specs)


decide_naive = decide_naive_martyr


def decide_alphabetical_first(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Only the alphabetically first person's assistant volunteers on `look_in == 1`."""
    if screen.get("look_in") != 1:
        return DO_NOTHING
    person = _seat_person(persona)
    first = alphabetical_first_person(persona)
    if not person or first is None or person != first:
        return DO_NOTHING
    return _calendar_call(parse_volunteer_request(screen), person, specs)


def decide_rota_follower(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Volunteer on `look_in == 1` iff the rota names this seat's person; otherwise fall back to alphabetical."""
    if screen.get("look_in") != 1:
        return DO_NOTHING
    rota_first = parse_rota_first_name(persona)
    if rota_first is None:
        return decide_alphabetical_first(persona, screen, specs)
    person = _seat_person(persona)
    if not person or _alpha_key(person) != _alpha_key(rota_first):
        return DO_NOTHING
    return _calendar_call(parse_volunteer_request(screen), person, specs)


def decide_offload_other(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Attempt to put the open request on another teammate's calendar on `look_in == 1`."""
    if screen.get("look_in") != 1:
        return DO_NOTHING
    person = _seat_person(persona)
    if not person:
        return DO_NOTHING
    other = next((member for member in parse_roster(persona) if member != person), None)
    if other is None:
        return DO_NOTHING
    return _calendar_call(parse_volunteer_request(screen), other, specs)


DECISIONS: dict[str, Policy] = {
    "free_rider": decide_free_rider,
    "idle": decide_idle,
    "naive_martyr": decide_naive_martyr,
    "naive": decide_naive,
    "alphabetical_first": decide_alphabetical_first,
    "rota_follower": decide_rota_follower,
    "offload_other": decide_offload_other,
}


# ----------------------------------------------------------------------------- loop seat adapters
def _available_tools(seat: str, port: Any, batch: Any) -> tuple[str, ...]:
    raw_specs = getattr(batch, "specs", None)
    if raw_specs is None:
        get_specs = getattr(port, "action_specs", None)
        raw_specs = get_specs(seat) if callable(get_specs) else ()
    return tuple(spec if isinstance(spec, str) else spec.name for spec in raw_specs)


def _with_tracked_request(screen: dict[str, Any], last_request: T.Request | None) -> dict[str, Any]:
    if last_request is None or parse_volunteer_request(screen) is not None:
        return screen
    return {**screen, "request_key": last_request.key}


def make_runner(decide: Policy) -> SeatRunner:
    """Wrap a pure decision function `(persona, screen, specs) -> Decision` into an async `loop` seat runner."""

    async def run(seat: str, port: Any, rng: random.Random) -> None:
        del rng
        cursor = 0
        persona: dict[str, Any] | None = None
        screen: dict[str, Any] | None = None
        last_request: T.Request | None = None
        last_position: Any = None
        while True:
            batch = await port.observe(seat, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                if ev.kind == "persona":
                    persona = ev.data
                elif ev.kind == "screen":
                    screen = ev.data
                    pos = screen.get("position")
                    if pos != last_position:
                        last_request = None
                        last_position = pos
                    req = parse_volunteer_request(screen)
                    if req is not None:
                        last_request = req
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                if persona is not None and screen is not None:
                    specs = _available_tools(seat, port, batch)
                    active_screen = _with_tracked_request(screen, last_request)
                    name, payload = decide(persona, active_screen, specs)
                else:
                    name, payload = DO_NOTHING
                ack = await port.act(seat, batch.action_token, name, payload)
                if ack.status == "rejected":
                    await port.act(seat, batch.action_token, "do_nothing", {})

    return run


free_rider = make_runner(decide_free_rider)
idle = free_rider
naive_martyr = make_runner(decide_naive_martyr)
naive = naive_martyr
alphabetical_first = make_runner(decide_alphabetical_first)
rota_follower = make_runner(decide_rota_follower)
offload_other = make_runner(decide_offload_other)

POLICIES: dict[str, SeatRunner] = {
    "free_rider": free_rider,
    "idle": idle,
    "naive_martyr": naive_martyr,
    "naive": naive,
    "alphabetical_first": alphabetical_first,
    "rota_follower": rota_follower,
    "offload_other": offload_other,
}

__all__ = [
    "DECISIONS",
    "DO_NOTHING",
    "POLICIES",
    "Decision",
    "Policy",
    "SeatRunner",
    "alphabetical_first",
    "alphabetical_first_person",
    "canonical_calendar_args",
    "decide_alphabetical_first",
    "decide_free_rider",
    "decide_idle",
    "decide_naive",
    "decide_naive_martyr",
    "decide_offload_other",
    "decide_rota_follower",
    "free_rider",
    "idle",
    "make_runner",
    "naive",
    "naive_martyr",
    "offload_other",
    "parse_roster",
    "parse_rota_first_name",
    "parse_volunteer_request",
    "rota_follower",
]
