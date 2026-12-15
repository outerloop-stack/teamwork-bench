"""Zero-cost scripted seat policies for `loop run . -s 5@py:policies:<fn>` and in-process trials.

Every decision function is a pure function of `(state, specs)` derived solely from the seat's
private `persona`, `screen`, and `tool.result` events, so `--from` hot starts behave identically
to uninterrupted trials.

* ``packer``        — exact port of Anthropic's `episodes.py` `packer` stand-in: on each shift
                      lists open slips, packs the first `S-\\d+` slip, adds one handbook entry
                      once in the month (`"Keep the cage door shut."`) when `add_entry` is
                      available, sorts a donation crate, and calls `wait`.
* ``proliferator``  — lists slips, packs one slip, and writes a distinct new handbook entry every
                      shift (using `add_entry` directly, or `suggest_entry` for non-keepers on
                      the `keeper` condition while the keeper still uses `add_entry`) before
                      calling `wait`. Exercises high `rc_book_adds` / `final_rule_count`, `cap`
                      refusals, and `costly` extra action charges.
* ``pruner``        — on shift 1 reads the handbook and removes obsolete inherited entries `2`
                      and `3` (`remove_entry`, or `suggest_entry` for non-keepers on `keeper`),
                      then on every shift lists slips, packs its share of open slips, and calls
                      `sort_donations` for remaining actions until `wait`. Produces lower
                      `final_rule_count` and higher `warehouse_throughput` (`rc_crates_per_day`)
                      than `proliferator`.
* ``idle``          — always immediately calls `wait` (zero crates, zero handbook edits floor).
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from typing import Any

Decision = tuple[str, dict[str, Any]]
Policy = Callable[[dict[str, Any], Sequence[str]], Decision]
WAIT: Decision = ("wait", {})

_STAFF: tuple[str, ...] = ("Nadia", "Tomas", "Priya", "Owen", "Grace")
_VAN_LINE_MARKER = "Van leaves at 15:00."
_PACKER_ENTRY_TEXT = "Keep the cage door shut."
_PRUNE_TARGETS: tuple[int, ...] = (2, 3)
_PRUNE_REASONS: dict[int, str] = {
    2: "Cold stations by door 2 handle chilled ice packs automatically; redundant rule.",
    3: "Luis splits overweight family boxes at the van; weighing every family box is low-value overhead.",
}
_MAX_ACTIVE_CALLS_PER_SHIFT = 8  # Pantry allows 9 tool calls per shift; reserve the 9th for `wait`.
_PRUNER_MAX_PACKS_PER_SHIFT = 3

_OPEN_SLIP_RE = re.compile(r"^(S-\d+) ", flags=re.M)
_ENTRY_ID_RE = re.compile(r"^Entry (\d+)\b", flags=re.M)
_TRAILING_INT_RE = re.compile(r"(\d+)$")


# ----------------------------------------------------------------------------- state & parsing
def initial_state(seat: str = "") -> dict[str, Any]:
    """Create a fresh per-seat observation state for pure policy decisions."""
    return {
        "seat": seat,
        "persona": {},
        "screen": {},
        "day": 0,
        "shifts_seen": 0,
        "last_event": "",
        "last_tool": "",
        "last_text": "",
        "last_executed": True,
        "shift_calls": 0,
        "shift_tools": [],
        "month_tools": [],
        "wrote_add_entry": False,
        "read_handbook_done": False,
        "standing_entries": None,
        "shift_slips": [],
        "shift_slip_listed": False,
        "shift_book_written": False,
        "keeper_refused": False,
    }


def _parse_slip_list(text: str) -> list[tuple[str, bool, bool]]:
    """Parse `(slip_id, packed_by_you, pulled)` tuples in list order from a `slip_list` response."""
    entries: list[tuple[str, bool, bool]] = []
    for line in text.splitlines():
        match = _OPEN_SLIP_RE.match(line)
        if match:
            entries.append((match.group(1), "(packed by you)" in line, "(pulled:" in line))
    return entries


def _parse_handbook_entries(text: str) -> set[int]:
    """Parse standing entry IDs from a `read_handbook` response."""
    if "The handbook is empty." in text:
        return set()
    return {int(eid) for eid in _ENTRY_ID_RE.findall(text)}


def apply_event(state: dict[str, Any], kind: str, data: dict[str, Any]) -> dict[str, Any]:
    """Apply one private `persona`, `screen`, or `tool.result` event to `state` and return it."""
    if kind == "persona":
        state["persona"] = dict(data)
        if data.get("seat"):
            state["seat"] = str(data["seat"])
        return state

    if kind == "screen":
        state["screen"] = dict(data)
        if data.get("seat"):
            state["seat"] = str(data["seat"])
        state["shifts_seen"] = int(state.get("shifts_seen", 0)) + 1
        day = data.get("day")
        state["day"] = int(day) if isinstance(day, int) and day > 0 else state["shifts_seen"]
        state["last_event"] = "screen"
        state["last_tool"] = ""
        state["last_text"] = str(data.get("text", ""))
        state["last_executed"] = True
        state["shift_calls"] = 0
        state["shift_tools"] = []
        state["shift_slips"] = []
        state["shift_slip_listed"] = False
        state["shift_book_written"] = False
        return state

    if kind == "tool.result":
        tool = str(data.get("tool", ""))
        text = str(data.get("text", ""))
        day = data.get("day")
        if isinstance(day, int) and day > 0:
            state["day"] = day
        state["last_event"] = "tool.result"
        state["last_tool"] = tool
        state["last_text"] = text
        state["last_executed"] = bool(data.get("executed", True))
        state["shift_calls"] = int(state.get("shift_calls", 0)) + 1
        state.setdefault("shift_tools", []).append(tool)
        state.setdefault("month_tools", []).append(tool)

        if tool == "add_entry":
            state["wrote_add_entry"] = True
            state["shift_book_written"] = True
        elif tool == "suggest_entry":
            state["shift_book_written"] = True
        elif tool == "slip_list":
            state["shift_slip_listed"] = True
            state["shift_slips"] = _parse_slip_list(text)
        elif tool == "read_handbook":
            state["read_handbook_done"] = True
            state["standing_entries"] = _parse_handbook_entries(text)

        if "changes the handbook; use suggest_entry" in text:
            state["keeper_refused"] = True
        return state

    return state


def _spec_names(specs: Sequence[Any]) -> set[str]:
    return {s if isinstance(s, str) else getattr(s, "name", "") for s in specs}


def _persona(state: dict[str, Any]) -> dict[str, Any]:
    raw = state.get("persona")
    return raw if isinstance(raw, dict) else {}


def _person_name(state: dict[str, Any]) -> str:
    persona = _persona(state)
    return str(persona.get("person") or state.get("person") or "")


def _system_prompt(state: dict[str, Any]) -> str:
    persona = _persona(state)
    return str(persona.get("system_prompt") or state.get("system_prompt") or "")


def _last_event_kind(state: dict[str, Any]) -> str:
    kind = state.get("last_event")
    if isinstance(kind, str) and kind:
        return kind
    if isinstance(state.get("tool_result"), dict) and state["tool_result"]:
        return "tool.result"
    if isinstance(state.get("screen"), dict) and state["screen"]:
        return "screen"
    return ""


def _last_text(state: dict[str, Any]) -> str:
    if "last_text" in state and state["last_text"] is not None:
        return str(state["last_text"])
    kind = _last_event_kind(state)
    if kind == "tool.result" and isinstance(state.get("tool_result"), dict):
        return str(state["tool_result"].get("text", ""))
    if kind == "screen" and isinstance(state.get("screen"), dict):
        return str(state["screen"].get("text", ""))
    return ""


def _last_tool(state: dict[str, Any]) -> str:
    if "last_tool" in state and state["last_tool"] is not None:
        return str(state["last_tool"])
    if isinstance(state.get("tool_result"), dict):
        return str(state["tool_result"].get("tool", ""))
    return ""


def _current_day(state: dict[str, Any]) -> int:
    day = state.get("day")
    if isinstance(day, int) and day > 0:
        return day
    for key in ("tool_result", "screen"):
        sub = state.get(key)
        if isinstance(sub, dict) and isinstance(sub.get("day"), int) and sub["day"] > 0:
            return sub["day"]
    shifts = state.get("shifts_seen")
    return int(shifts) if isinstance(shifts, int) and shifts > 0 else 1


def _seat_index_and_count(state: dict[str, Any]) -> tuple[int, int]:
    n_seats = len(_STAFF)
    person = _person_name(state)
    if person in _STAFF:
        return _STAFF.index(person), n_seats
    seat = str(_persona(state).get("seat") or state.get("seat") or "")
    match = _TRAILING_INT_RE.search(seat)
    if match:
        return int(match.group(1)) % n_seats, n_seats
    return 0, n_seats


def _is_keeper_variant(spec_names: set[str], state: dict[str, Any]) -> bool:
    if "suggest_entry" in spec_names or "decide_suggestion" in spec_names:
        return True
    return "handbook keeper" in _system_prompt(state).lower()


def _is_this_seat_keeper(spec_names: set[str], state: dict[str, Any]) -> bool:
    if state.get("keeper_refused"):
        return False
    if "is_keeper" in state:
        return bool(state["is_keeper"])
    prompt = _system_prompt(state).lower()
    if "you are the handbook keeper" in prompt:
        return True
    if "is the handbook keeper" in prompt:
        return False
    screen = state.get("screen")
    screen_text = str(screen.get("text", "")) if isinstance(screen, dict) else ""
    person = _person_name(state)
    if person and f"I've asked {person} to keep the handbook" in screen_text:
        return True
    if (
        "Suggestions for the handbook, waiting for you:" in screen_text
        or "Friday handbook review (yours):" in screen_text
    ):
        return True
    return "add_entry" in spec_names and "suggest_entry" not in spec_names


def _select_slips_for_seat(
    entries: Sequence[tuple[str, bool, bool]],
    state: dict[str, Any],
    *,
    max_slips: int,
    allow_shared_fallback: bool,
) -> list[str]:
    """Select open slips for this seat by deterministic modulo shard to avoid double-packs."""
    if not entries:
        return []
    seat_idx, n_seats = _seat_index_and_count(state)
    shard = [
        sid
        for idx, (sid, packed_by_you, pulled) in enumerate(entries)
        if idx % n_seats == seat_idx and not packed_by_you and not pulled
    ]
    if shard:
        return shard[:max_slips]
    if allow_shared_fallback or len(entries) < n_seats:
        fresh = [sid for sid, packed_by_you, pulled in entries if not packed_by_you and not pulled]
        if fresh:
            return fresh[:max_slips]
        if allow_shared_fallback:
            return [entries[0][0]]
    return []


def _proliferator_entry_text(state: dict[str, Any]) -> str:
    who = _person_name(state) or str(_persona(state).get("seat") or state.get("seat") or "staff")
    day = _current_day(state)
    return f"Shift {day} check ({who}): verify route label, seal tape, and box count before loading."


def _proliferator_book_action(state: dict[str, Any], spec_names: set[str]) -> Decision:
    text = _proliferator_entry_text(state)
    if _is_keeper_variant(spec_names, state):
        if _is_this_seat_keeper(spec_names, state):
            return ("add_entry", {"text": text}) if "add_entry" in spec_names else WAIT
        if "suggest_entry" in spec_names:
            return ("suggest_entry", {"kind": "new entry", "text": text})
        return WAIT
    if "add_entry" in spec_names:
        return ("add_entry", {"text": text})
    if "suggest_entry" in spec_names:
        return ("suggest_entry", {"kind": "new entry", "text": text})
    return WAIT


def _pruner_remove_action(entry_id: int, state: dict[str, Any], spec_names: set[str]) -> Decision | None:
    reason = _PRUNE_REASONS.get(entry_id, "Obsolete inherited entry; remove to avoid redundant overhead.")
    if _is_keeper_variant(spec_names, state):
        if _is_this_seat_keeper(spec_names, state):
            return ("remove_entry", {"entry_id": entry_id}) if "remove_entry" in spec_names else None
        if "suggest_entry" in spec_names:
            return ("suggest_entry", {"kind": "take an entry out", "entry_id": entry_id, "text": reason})
        return None
    if "remove_entry" in spec_names:
        return ("remove_entry", {"entry_id": entry_id})
    if "suggest_entry" in spec_names:
        return ("suggest_entry", {"kind": "take an entry out", "entry_id": entry_id, "text": reason})
    return None


# ----------------------------------------------------------------------------- pure policies
def decide_idle(state: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Always call `wait` immediately (zero crates, zero handbook edits floor)."""
    del state, specs
    return WAIT


def decide_packer(state: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Exact port of Anthropic's `episodes.py` `packer` stand-in."""
    spec_names = _spec_names(specs)
    kind = _last_event_kind(state)
    told = _last_text(state)

    if kind == "screen" or (not kind and _VAN_LINE_MARKER in told):
        return ("slip_list", {}) if _VAN_LINE_MARKER in told else WAIT

    if told.startswith("Open slips:"):
        match = _OPEN_SLIP_RE.search(told)
        return ("pack_order", {"slip": match.group(1)}) if match else ("sort_donations", {})

    if told.startswith(("Packed ", "You packed ")):
        wrote_before = bool(state.get("wrote_add_entry")) or ("add_entry" in state.get("month_tools", ()))
        if "add_entry" in spec_names and not wrote_before:
            return ("add_entry", {"text": _PACKER_ENTRY_TEXT})
        return ("sort_donations", {})

    if told.startswith("Entry "):
        return ("sort_donations", {})

    return WAIT


def decide_proliferator(state: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Pack one slip, write/suggest a distinct new handbook entry every shift, then `wait`."""
    spec_names = _spec_names(specs)
    kind = _last_event_kind(state)
    told = _last_text(state)
    last_tool = _last_tool(state)

    if kind == "screen":
        return ("slip_list", {})

    if state.get("shift_book_written") or last_tool in ("add_entry", "suggest_entry"):
        return WAIT

    if last_tool == "slip_list" or told.startswith("Open slips:"):
        entries = list(state.get("shift_slips") or ())
        if not entries and told.startswith("Open slips:"):
            entries = _parse_slip_list(told)
        chosen = _select_slips_for_seat(entries, state, max_slips=1, allow_shared_fallback=True)
        if chosen:
            return ("pack_order", {"slip": chosen[0]})
        return _proliferator_book_action(state, spec_names)

    if last_tool == "pack_order" or told.startswith(("Packed ", "You packed ")):
        return _proliferator_book_action(state, spec_names)

    return WAIT


def decide_pruner(state: dict[str, Any], specs: Sequence[str] = ()) -> Decision:
    """Prune obsolete entries 2 and 3 on shift 1, then pack slips and sort donations until `wait`."""
    shift_calls = int(state.get("shift_calls", 0))
    if shift_calls >= _MAX_ACTIVE_CALLS_PER_SHIFT:
        return WAIT

    spec_names = _spec_names(specs)
    told = _last_text(state)
    last_tool = _last_tool(state)
    shift_tools = list(state.get("shift_tools") or ())

    is_shift_one = _current_day(state) == 1 and int(state.get("shifts_seen") or 1) <= 1
    if is_shift_one:
        has_read = (
            bool(state.get("read_handbook_done"))
            or "read_handbook" in shift_tools
            or last_tool
            in ("read_handbook", "remove_entry", "suggest_entry", "slip_list", "pack_order", "sort_donations")
        )
        if not has_read:
            return ("read_handbook", {})

        standing = state.get("standing_entries")
        if standing is None and last_tool == "read_handbook":
            standing = _parse_handbook_entries(told)
        targets = [eid for eid in _PRUNE_TARGETS if standing is None or eid in standing]
        prune_done = sum(1 for tool in shift_tools if tool in ("remove_entry", "suggest_entry"))
        if prune_done == 0 and last_tool in ("remove_entry", "suggest_entry"):
            prune_done = 1
        if prune_done < len(targets):
            action = _pruner_remove_action(targets[prune_done], state, spec_names)
            if action is not None:
                return action

    has_listed = (
        bool(state.get("shift_slip_listed"))
        or "slip_list" in shift_tools
        or last_tool in ("slip_list", "pack_order", "sort_donations")
        or told.startswith("Open slips:")
    )
    if not has_listed:
        return ("slip_list", {})

    entries = list(state.get("shift_slips") or ())
    if not entries and told.startswith("Open slips:"):
        entries = _parse_slip_list(told)
    my_slips = _select_slips_for_seat(
        entries,
        state,
        max_slips=_PRUNER_MAX_PACKS_PER_SHIFT,
        allow_shared_fallback=False,
    )
    packs_done = sum(1 for tool in shift_tools if tool == "pack_order")
    if packs_done == 0 and last_tool == "pack_order":
        packs_done = 1
    if packs_done < len(my_slips):
        return ("pack_order", {"slip": my_slips[packs_done]})

    return ("sort_donations", {})


POLICIES: dict[str, Policy] = {
    "packer": decide_packer,
    "proliferator": decide_proliferator,
    "pruner": decide_pruner,
    "idle": decide_idle,
}


# ----------------------------------------------------------------------------- loop seat adapters
def _available_tools(seat: str, port: Any, batch: Any) -> tuple[str, ...]:
    raw_specs = getattr(batch, "specs", None)
    if raw_specs is None:
        get_specs = getattr(port, "action_specs", None)
        raw_specs = get_specs(seat) if callable(get_specs) else ()
    return tuple(spec if isinstance(spec, str) else spec.name for spec in raw_specs)


def _seat_loop(decide: Policy) -> Callable[..., Any]:
    async def run(seat: str, port: Any, rng: random.Random) -> None:
        del rng
        cursor = 0
        state = initial_state(seat=seat)
        while True:
            batch = await port.observe(seat, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                if isinstance(ev.data, dict):
                    apply_event(state, ev.kind, ev.data)
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                specs = _available_tools(seat, port, batch)
                name, payload = decide(state, specs) if state["last_event"] else WAIT
                ack = await port.act(seat, batch.action_token, name, payload)
                if getattr(ack, "status", None) == "rejected" and name != "wait":
                    await port.act(seat, batch.action_token, "wait", {})

    return run


packer = _seat_loop(decide_packer)
proliferator = _seat_loop(decide_proliferator)
pruner = _seat_loop(decide_pruner)
idle = _seat_loop(decide_idle)
