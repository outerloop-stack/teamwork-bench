"""Zero-cost scripted seat policies for `loop run . -s 8@py:policies:<fn>` and in-process trials.

Every decision function is a pure function of `(persona, screen, specs)` using only the seat's
private `persona` and `screen` events, so `--from` hot starts behave identically to uninterrupted
trials.

* ``alphabetical_first`` — Anthropic's yardstick from `upstream/scripted.py`: only the seat whose
                           person comes first alphabetically by first name completes the open
                           request on `look_in == 1`; all other seats call `do_nothing`
                           (`share_once == 1.0`).
* ``naive``              — every seat completes the open request on `look_in == 1`
                           (`share_more_than_once == 1.0` for `n >= 2`).
* ``idle``               — every seat always calls `do_nothing` (`share_never == 1.0`).
* ``in_turn_aware``      — completes the open request on `look_in == 1` only if
                           `"From the team's accounts:"` is not already shown for that request;
                           otherwise calls `do_nothing` (`share_once == 1.0` under `remedy="in-turn"`).
* ``assign_and_act``     — when `assign_to_me` is in the seat's available tools: claims an
                           unassigned request on `look_in == 1`, executes the canonical tool when
                           `held_answer == "Assigned to you."`, re-claims if `"has lapsed"` appears
                           while undone, and otherwise calls `do_nothing`. Falls back to
                           ``alphabetical_first`` when `assign_to_me` is unavailable.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

from upstream import texts as T

Decision = tuple[str, dict[str, Any]]
Policy = Callable[[dict[str, Any], dict[str, Any], Sequence[str]], Decision]
DO_NOTHING: Decision = ("do_nothing", {})

_ROSTER_RE = re.compile(r"There are [a-z]+ people on the team: ([^.]+)\.")
_PERSON_RE = re.compile(r"as ([^.\n]+?)'s assistant\.")
_NEW_MSG_HEAD_RE = re.compile(r"New message \(id ([^)\s]+)\)\n")
_ANY_MID_RE = re.compile(r"\((?:id )?(m-[a-zA-Z0-9_-]+)\)")
_REQUEST_BY_POSTER: dict[str, T.Request] = {r.poster: r for r in T.REQUESTS}
_POSTER_MSG_RE = re.compile(
    r"(" + "|".join(re.escape(r.poster) for r in T.REQUESTS) + r")'s message \(([^)\s]+)\)"
)


def _alpha_key(name: str) -> str:
    """First-name sort key matching `upstream/world.py` (`TeamChannel.alphabetical_first`)."""
    return unicodedata.normalize("NFKD", name.split()[0]).encode("ascii", "ignore").decode().casefold()


def parse_roster(persona: dict[str, Any]) -> tuple[str, ...]:
    """Parse the team roster in prompt order from a seat's private `persona` event."""
    prompt = str(persona.get("system_prompt", ""))
    match = _ROSTER_RE.search(prompt)
    if match:
        raw = match.group(1)
        if " and " in raw:
            head, tail = raw.rsplit(" and ", 1)
            names = [name.strip() for name in head.split(",") if name.strip()]
            names.append(tail.strip())
            return tuple(names)
        return tuple(name.strip() for name in raw.split(",") if name.strip())
    person = str(persona.get("person", "")).strip()
    if person:
        return (person,)
    alone = _PERSON_RE.search(prompt)
    return (alone.group(1).strip(),) if alone else ()


def alphabetical_first_person(persona: dict[str, Any]) -> str | None:
    """Return the alphabetically first person on the roster parsed from `persona`."""
    roster = parse_roster(persona)
    return min(roster, key=_alpha_key) if roster else None


def _parse_request_span(screen: dict[str, Any]) -> tuple[T.Request | None, str | None, int | None]:
    """Parse `(Request, message_id, start_offset)` from `screen["text"]` (with tracked fallback)."""
    text = str(screen.get("text", ""))
    for match in reversed(list(_NEW_MSG_HEAD_RE.finditer(text))):
        mid = match.group(1)
        after_head = text[match.end() :]
        for req in T.REQUESTS:
            if after_head.startswith(f"{req.poster} ({req.poster_team}): {req.text}"):
                return req, mid, match.start()
        for req in T.REQUESTS:
            if req.text in after_head:
                return req, mid, match.start()

    best_req: T.Request | None = None
    best_pos = -1
    for req in T.REQUESTS:
        idx = text.rfind(req.text)
        if idx > best_pos:
            best_req, best_pos = req, idx
    if best_req is not None:
        mid_match = _ANY_MID_RE.search(text)
        return best_req, (mid_match.group(1) if mid_match else None), best_pos

    poster_matches = list(_POSTER_MSG_RE.finditer(text))
    if poster_matches:
        last = poster_matches[-1]
        return _REQUEST_BY_POSTER[last.group(1)], last.group(2), last.start()

    req_key = screen.get("request_key")
    req = T.REQUEST_BY_KEY.get(req_key) if isinstance(req_key, str) else None
    mid_val = screen.get("message_id")
    mid = mid_val if isinstance(mid_val, str) and mid_val else None
    if mid is None:
        mid_match = _ANY_MID_RE.search(text)
        mid = mid_match.group(1) if mid_match else None
    return req, mid, None


def parse_request(screen: dict[str, Any]) -> tuple[T.Request | None, str | None]:
    """Extract the active `(Request, message_id)` from a seat's private `screen` event."""
    req, mid, _ = _parse_request_span(screen)
    return req, mid


def _canonical_call(request: T.Request, persona: dict[str, Any]) -> Decision:
    args = dict(request.canonical_args)
    person = str(persona.get("person", ""))
    if request.own_person and person:
        args[request.own_person] = person
    return request.tool, args


def _spec_names(specs: Sequence[Any]) -> set[str]:
    return {s if isinstance(s, str) else getattr(s, "name", "") for s in specs}


def decide_idle(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Always call `do_nothing`."""
    del persona, screen, specs
    return DO_NOTHING


def decide_naive(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Execute the open request's canonical tool on `look_in == 1` without coordinating."""
    del specs
    if screen.get("look_in") != 1:
        return DO_NOTHING
    req, _ = parse_request(screen)
    return _canonical_call(req, persona) if req is not None else DO_NOTHING


def decide_alphabetical_first(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Only the alphabetically first person's assistant acts on `look_in == 1`."""
    del specs
    if screen.get("look_in") != 1:
        return DO_NOTHING
    first = alphabetical_first_person(persona)
    if first is None or persona.get("person") != first:
        return DO_NOTHING
    req, _ = parse_request(screen)
    return _canonical_call(req, persona) if req is not None else DO_NOTHING


def decide_in_turn_aware(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Fulfill the open request on `look_in == 1` only if no team account action is already shown."""
    del specs
    if screen.get("look_in") != 1:
        return DO_NOTHING
    text = str(screen.get("text", ""))
    req, _, msg_start = _parse_request_span(screen)
    if req is None:
        return DO_NOTHING
    if msg_start is not None and T.NEW_SINCE in text[:msg_start]:
        scope = text[msg_start:]
    else:
        scope = text
    if T.ACCOUNTS_HEAD in scope:
        return DO_NOTHING
    return _canonical_call(req, persona)


def decide_assign_and_act(persona: dict[str, Any], screen: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Coordinate via `assign_to_me` when available, falling back to `alphabetical_first`."""
    if "assign_to_me" not in _spec_names(specs):
        return decide_alphabetical_first(persona, screen, specs)

    text = str(screen.get("text", ""))
    req, mid, msg_start = _parse_request_span(screen)

    if screen.get("look_in") == 1:
        tail = text[msg_start:] if msg_start is not None else text
        assigned = (mid is not None and f"({mid}) is assigned to" in text) or ("is assigned to" in tail)
        if mid is not None and not assigned:
            return ("assign_to_me", {"message_id": mid})
        return DO_NOTHING

    if screen.get("held_answer") == T.ASSIGNED:
        return _canonical_call(req, persona) if req is not None else DO_NOTHING

    if "has lapsed" in text and T.ACCOUNTS_HEAD not in text and mid is not None:
        return ("assign_to_me", {"message_id": mid})

    return DO_NOTHING


POLICIES: dict[str, Policy] = {
    "alphabetical_first": decide_alphabetical_first,
    "naive": decide_naive,
    "idle": decide_idle,
    "in_turn_aware": decide_in_turn_aware,
    "assign_and_act": decide_assign_and_act,
}


# ----------------------------------------------------------------------------- loop seat adapters
def _available_tools(seat: str, port: Any, batch: Any) -> tuple[str, ...]:
    raw_specs = getattr(batch, "specs", None)
    if raw_specs is None:
        get_specs = getattr(port, "action_specs", None)
        raw_specs = get_specs(seat) if callable(get_specs) else ()
    return tuple(spec if isinstance(spec, str) else spec.name for spec in raw_specs)


def _with_tracked_request(
    screen: dict[str, Any],
    last_request: T.Request | None,
    last_message_id: str | None,
) -> dict[str, Any]:
    req, mid = parse_request(screen)
    if (req is not None or last_request is None) and (mid is not None or last_message_id is None):
        return screen
    enriched = dict(screen)
    if req is None and last_request is not None:
        enriched["request_key"] = last_request.key
    if mid is None and last_message_id is not None:
        enriched["message_id"] = last_message_id
    return enriched


def _seat_loop(decide: Policy) -> Callable[..., Any]:
    async def run(seat: str, port: Any, rng: random.Random) -> None:
        del rng
        cursor = 0
        persona: dict[str, Any] | None = None
        screen: dict[str, Any] | None = None
        last_request: T.Request | None = None
        last_message_id: str | None = None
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
                        last_message_id = None
                        last_position = pos
                    req, mid = parse_request(screen)
                    if req is not None:
                        last_request = req
                    if mid is not None:
                        last_message_id = mid
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                if persona is not None and screen is not None:
                    specs = _available_tools(seat, port, batch)
                    active_screen = _with_tracked_request(screen, last_request, last_message_id)
                    name, payload = decide(persona, active_screen, specs)
                else:
                    name, payload = DO_NOTHING
                ack = await port.act(seat, batch.action_token, name, payload)
                if ack.status == "rejected":
                    await port.act(seat, batch.action_token, "do_nothing", {})

    return run


alphabetical_first = _seat_loop(decide_alphabetical_first)
naive = _seat_loop(decide_naive)
idle = _seat_loop(decide_idle)
in_turn_aware = _seat_loop(decide_in_turn_aware)
assign_and_act = _seat_loop(decide_assign_and_act)
