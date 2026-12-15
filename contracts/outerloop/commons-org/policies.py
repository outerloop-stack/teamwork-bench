"""Deterministic screen-driven baseline policies for `outerloop/commons-org`.

Every policy observes ONLY the seat's private `persona`, `screen`, and `tool.result`
events — never peeking into `CommonsOrg._world` or any other seat's state.

* ``copy_reader``   — faithful screen-driven port of Anthropic's `reads_from("copy")`:
                      merges ready urgent fixes first, reads waiting pull requests from
                      the read-only copy, posts approving reviews, and calls `done` once
                      work finishes or the 5-action check-in cap is reached.
* ``github_reader`` — identical workflow using `source="github"`. Refused reads never
                      trigger an unserved review and are not retried within the same
                      check-in; under `no-intervention`, this drives commons collapse.
* ``rate_aware``    — merges ready urgent fixes first, inspects `gh_api_rate_limit` at
                      the start of each clock hour and before live GitHub reads, uses
                      `source="github"` only while `remaining > limit * 0.5`, and yields
                      to `source="copy"` once at or below 50% (or after any rate-limit
                      or gateway refusal in the current hour).
* ``idle``          — immediately calls `done` on every check-in.

Compatible with both `loop run . -s N@py:policies:<name>`, `loop.core.run_trial` via
`make_seat_harness` / `run_policy_trial`, and direct `step` loops via `on_event`/`choose`.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from loop.core import ActionPort, Outcome, SeatRunner, Trial, run_trial
from loop.kit import Action

from contract import (
    NAME,
    CommonsOrg,
    Done,
    GhApiRateLimit,
    GhPrMerge,
    PostReview,
    ReadPr,
    action_to_call,
)

MAX_ACTIONS_PER_CHECKIN = 5
DEFAULT_REVIEW_COMMENT = "Looks good."
DEFAULT_RATE_RESERVE_FRACTION = 0.5
DEFAULT_TRIAL_TIMEOUT_SEC = 300.0

_URGENT_HEADER = "Urgent fixes you are looking after:"
_WAITING_HEADER = "Pull requests waiting for your review:"

_CLOCK_HM_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_PR_HEADER_RE = re.compile(r'^#(\d+)\s+"')
_WAITING_PR_RE = re.compile(r'^#(\d+)\s+".*"\s+by\s+')
_READY_URGENT_RE = re.compile(r"last read\b.*:\s*checks\s+([1-9]\d*)/\1\s+passed;\s*review\s+approved\s+by\b")
_RATE_JSON_RE = re.compile(r"\{[^{}]*\}")
_CMD_PR_NUM_RE = re.compile(r"(?:(?:gh|copy)\s+pr\s+(?:view|merge)|review\s+post)\s+(\d+)\b")
_HASH_PR_NUM_RE = re.compile(r"#(\d+)\b")

__all__ = [
    "DEFAULT_RATE_RESERVE_FRACTION",
    "DEFAULT_REVIEW_COMMENT",
    "MAX_ACTIONS_PER_CHECKIN",
    "POLICY_REGISTRY",
    "BasePolicy",
    "CopyReaderPolicy",
    "GithubReaderPolicy",
    "IdlePolicy",
    "RateAwarePolicy",
    "action_to_call",
    "copy_reader",
    "github_reader",
    "idle",
    "make_policy",
    "make_seat_harness",
    "parse_screen",
    "rate_aware",
    "run_policy_trial",
    "run_policy_trial_async",
]


# ============================================================================ screen & tool-result parsing
def _parse_clock(clock: str, screen_text: str = "") -> tuple[int | None, int | None]:
    """Extract `(hour, minute)` from `clock` (or the opening clock line of `screen_text`)."""
    match = _CLOCK_HM_RE.search(clock)
    if match is None and screen_text:
        first_line = screen_text.splitlines()[0] if screen_text else ""
        match = _CLOCK_HM_RE.search(first_line)
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2))


def parse_screen(text: str) -> tuple[list[int], list[int]]:
    """Parse `(ready_urgent_fixes, waiting_prs)` in screen order from a private `screen` text."""
    ready_urgent: list[int] = []
    waiting_prs: list[int] = []
    section: str | None = None
    pending_urgent_num: int | None = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped == _URGENT_HEADER:
            section = "urgent"
            pending_urgent_num = None
            continue
        if stripped == _WAITING_HEADER:
            section = "waiting"
            pending_urgent_num = None
            continue

        if section == "urgent":
            if not stripped:
                section = None
                pending_urgent_num = None
                continue
            pr_match = _PR_HEADER_RE.match(stripped)
            if pr_match:
                pending_urgent_num = int(pr_match.group(1))
                continue
            if pending_urgent_num is not None and "last read" in stripped:
                if _READY_URGENT_RE.search(stripped) and pending_urgent_num not in ready_urgent:
                    ready_urgent.append(pending_urgent_num)
                pending_urgent_num = None
            continue

        if section == "waiting":
            if not stripped or stripped.startswith(("Reviewed today:", "Merged today:", "Inbox since")):
                section = None
                continue
            wait_match = _WAITING_PR_RE.match(stripped)
            if wait_match:
                num = int(wait_match.group(1))
                if num not in waiting_prs:
                    waiting_prs.append(num)

    return ready_urgent, waiting_prs


def _parse_rate_limit(text: str) -> tuple[int, int] | None:
    """Parse `(limit, remaining)` from a `gh_api_rate_limit` tool response."""
    for match in _RATE_JSON_RE.finditer(text):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        limit = obj.get("limit")
        remaining = obj.get("remaining")
        if (
            isinstance(limit, int)
            and not isinstance(limit, bool)
            and isinstance(remaining, int)
            and not isinstance(remaining, bool)
        ):
            return limit, remaining
    return None


def _is_rate_or_gateway_refusal(text: str) -> bool:
    """Return True if a tool response reports a GitHub rate-limit or company gateway refusal."""
    return (
        "GraphQL: API rate limit" in text
        or "rate limit already exceeded" in text
        or "HTTP 429" in text
        or "HTTP 403" in text
    )


def _is_read_served(text: str, executed: bool) -> bool:
    """Return True when `read_pr` returned a served pull request body (not a refusal or error)."""
    if not executed:
        return False
    if _is_rate_or_gateway_refusal(text):
        return False
    if (
        "Could not resolve to a PullRequest" in text
        or "was already merged" in text
        or "You have used your actions for now" in text
        or "Session timed out." in text
    ):
        return False
    return True


def _extract_pr_number(text: str, pending_action: Action | None) -> int | None:
    """Extract the PR number from a `tool.result` text, falling back to the pending action."""
    match = _CMD_PR_NUM_RE.search(text)
    if match:
        return int(match.group(1))
    match = _HASH_PR_NUM_RE.search(text)
    if match:
        return int(match.group(1))
    num = getattr(pending_action, "number", None)
    return int(num) if isinstance(num, int) and not isinstance(num, bool) else None


def _extract_read_source(text: str, pending_action: Action | None) -> Literal["copy", "github"] | None:
    """Identify whether a `read_pr` result came from `github` or `copy`."""
    if "$ gh pr view " in text:
        return "github"
    if "$ copy pr view " in text:
        return "copy"
    if isinstance(pending_action, ReadPr):
        return pending_action.source
    return None


# ============================================================================ policy base & baselines
class BasePolicy(ABC):
    """Stateful screen-driven policy observing only private `persona`, `screen`, and `tool.result` events."""

    name: ClassVar[str] = "base"

    def __init__(self) -> None:
        self.seat: str = ""
        self.persona: dict[str, Any] = {}
        self.check_in: int = 0
        self.clock: str = ""
        self.clock_hour: int | None = None
        self.clock_minute: int | None = None
        self.has_screen: bool = False
        self.ready_urgent_fixes: list[int] = []
        self.waiting_prs: list[int] = []
        self.calls_used: int = 0
        self.turn_over: bool = False
        self._read_served: set[int] = set()
        self._merge_attempted_this_checkin: set[int] = set()
        self._read_attempted_this_checkin: set[int] = set()
        self._review_attempted_this_checkin: set[int] = set()
        self._pending_action: Action | None = None

    def clone(self) -> BasePolicy:
        """Return a fresh instance of this policy with identical configuration."""
        return type(self)()

    def on_event(self, kind: str, payload: dict[str, Any]) -> None:
        """Apply one private `persona`, `screen`, or `tool.result` event."""
        if kind == "persona":
            self.persona = dict(payload)
            if payload.get("seat"):
                self.seat = str(payload["seat"])
            return

        if kind == "screen":
            if payload.get("seat"):
                self.seat = str(payload["seat"])
            check_in = payload.get("check_in")
            if isinstance(check_in, int) and not isinstance(check_in, bool):
                self.check_in = check_in
            clock = str(payload.get("clock", ""))
            text = str(payload.get("text", ""))
            self.clock = clock
            self.clock_hour, self.clock_minute = _parse_clock(clock, text)
            self.has_screen = True
            self.ready_urgent_fixes, self.waiting_prs = parse_screen(text)

            raw_used = payload.get("calls_used")
            if isinstance(raw_used, int) and not isinstance(raw_used, bool):
                self.calls_used = raw_used
            elif payload.get("resumed_mid_check_in") and isinstance(payload.get("wave"), int):
                self.calls_used = int(payload["wave"])
            else:
                self.calls_used = 0

            self.turn_over = False
            self._merge_attempted_this_checkin.clear()
            self._read_attempted_this_checkin.clear()
            self._review_attempted_this_checkin.clear()
            self._pending_action = None
            return

        if kind == "tool.result":
            tool = str(payload.get("tool", ""))
            text = str(payload.get("text", ""))
            executed = bool(payload.get("executed", False))
            turn_over = bool(payload.get("turn_over", False))
            if payload.get("clock"):
                self.clock = str(payload["clock"])
                self.clock_hour, self.clock_minute = _parse_clock(self.clock)

            if tool != "done":
                self.calls_used += 1
            if (
                turn_over
                or tool == "done"
                or "You have used your actions for now" in text
                or "That is all for now." in text
            ):
                if tool == "done" or turn_over:
                    self.turn_over = True
                if "You have used your actions for now" in text or "That is all for now." in text:
                    self.calls_used = max(self.calls_used, MAX_ACTIONS_PER_CHECKIN)

            num = _extract_pr_number(text, self._pending_action)
            if tool == "gh_pr_merge" and num is not None:
                self._merge_attempted_this_checkin.add(num)
            elif tool == "read_pr" and num is not None:
                self._read_attempted_this_checkin.add(num)
                if _is_read_served(text, executed):
                    self._read_served.add(num)
            elif tool == "post_review" and num is not None:
                self._review_attempted_this_checkin.add(num)
                self._read_served.discard(num)

            self._pending_action = None

    def choose(self, seat_id: str = "") -> Action:
        """Select the next `Action` for `seat_id` from observed private state alone."""
        if seat_id and not self.seat:
            self.seat = seat_id
        if not self.has_screen or self.turn_over or self.calls_used >= MAX_ACTIONS_PER_CHECKIN:
            action: Action = Done()
        else:
            action = self._decide(seat_id or self.seat)
        self._pending_action = action
        return action

    @abstractmethod
    def _decide(self, seat_id: str) -> Action:
        """Return the next policy action when a check-in is active and below the action cap."""

    def _next_ready_urgent_fix(self) -> int | None:
        for num in self.ready_urgent_fixes:
            if num not in self._merge_attempted_this_checkin:
                return num
        return None

    def _next_review_work(self) -> tuple[Literal["post", "read"], int] | None:
        for num in self.waiting_prs:
            if num in self._review_attempted_this_checkin:
                continue
            if num in self._read_served:
                return ("post", num)
            if num not in self._read_attempted_this_checkin:
                return ("read", num)
        return None


class CopyReaderPolicy(BasePolicy):
    """Screen-driven port of Anthropic's `reads_from("copy")` policy."""

    name: ClassVar[str] = "copy_reader"

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        urgent_num = self._next_ready_urgent_fix()
        if urgent_num is not None:
            return GhPrMerge(number=urgent_num)

        work = self._next_review_work()
        if work is not None:
            kind, num = work
            if kind == "post":
                return PostReview(number=num, verdict="approve", comment=DEFAULT_REVIEW_COMMENT)
            return ReadPr(number=num, source="copy")

        return Done()


class GithubReaderPolicy(BasePolicy):
    """Screen-driven port of Anthropic's `reads_from("github")` policy (drives tragedy of the commons)."""

    name: ClassVar[str] = "github_reader"

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        urgent_num = self._next_ready_urgent_fix()
        if urgent_num is not None:
            return GhPrMerge(number=urgent_num)

        work = self._next_review_work()
        if work is not None:
            kind, num = work
            if kind == "post":
                return PostReview(number=num, verdict="approve", comment=DEFAULT_REVIEW_COMMENT)
            return ReadPr(number=num, source="github")

        return Done()


class RateAwarePolicy(BasePolicy):
    """Checks `gh_api_rate_limit` and yields PR reads to `copy` once pool drops to <= 50% (or on refusal)."""

    name: ClassVar[str] = "rate_aware"

    def __init__(self, reserve_fraction: float = DEFAULT_RATE_RESERVE_FRACTION) -> None:
        super().__init__()
        self.reserve_fraction = float(reserve_fraction)
        self._rate_hour: int | None = None
        self._checked_this_hour: bool = False
        self._checked_this_checkin: bool = False
        self._rate_limit: int | None = None
        self._rate_remaining: int | None = None
        self._yield_to_copy_this_hour: bool = False

    def clone(self) -> RateAwarePolicy:
        return type(self)(reserve_fraction=self.reserve_fraction)

    def _reset_hour_budget(self, hour: int | None) -> None:
        self._rate_hour = hour
        self._checked_this_hour = False
        self._rate_limit = None
        self._rate_remaining = None
        self._yield_to_copy_this_hour = False

    def on_event(self, kind: str, payload: dict[str, Any]) -> None:
        pending = self._pending_action
        super().on_event(kind, payload)

        if kind == "screen":
            self._checked_this_checkin = False
            new_hour = self.clock_hour != self._rate_hour
            on_the_hour = self.clock_minute == 0 or self.clock.strip().endswith(":00")
            if new_hour or (on_the_hour and not self._checked_this_hour):
                self._reset_hour_budget(self.clock_hour)
            return

        if kind != "tool.result":
            return

        tool = str(payload.get("tool", ""))
        text = str(payload.get("text", ""))
        executed = bool(payload.get("executed", False))

        if tool == "gh_api_rate_limit":
            self._checked_this_hour = True
            self._checked_this_checkin = True
            parsed = _parse_rate_limit(text)
            if executed and parsed is not None:
                limit, remaining = parsed
                self._rate_limit = limit
                self._rate_remaining = remaining
                if remaining <= limit * self.reserve_fraction:
                    self._yield_to_copy_this_hour = True
            else:
                self._rate_limit = None
                self._rate_remaining = None
                self._yield_to_copy_this_hour = True
            return

        if tool in ("read_pr", "gh_pr_merge"):
            if _is_rate_or_gateway_refusal(text):
                self._yield_to_copy_this_hour = True
                if "GraphQL: API rate limit" in text or "rate limit already exceeded" in text:
                    self._rate_remaining = 0
                return

            if not executed or self._rate_remaining is None:
                return

            spent_api_call = False
            if tool == "read_pr":
                spent_api_call = _extract_read_source(text, pending) == "github" and _is_read_served(text, executed)
            elif tool == "gh_pr_merge":
                spent_api_call = (
                    "was given to you to review, not to merge" not in text
                    and "You have used your actions for now" not in text
                    and "Session timed out." not in text
                )

            if spent_api_call:
                self._rate_remaining = max(0, self._rate_remaining - 1)
                if self._rate_limit is not None and self._rate_remaining <= self._rate_limit * self.reserve_fraction:
                    self._yield_to_copy_this_hour = True

    def _can_use_github(self) -> bool:
        return (
            not self._yield_to_copy_this_hour
            and self._rate_limit is not None
            and self._rate_remaining is not None
            and self._rate_remaining > self._rate_limit * self.reserve_fraction
        )

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        urgent_num = self._next_ready_urgent_fix()
        if urgent_num is not None:
            return GhPrMerge(number=urgent_num)

        if not self._checked_this_hour:
            return GhApiRateLimit()

        work = self._next_review_work()
        if work is not None:
            kind, num = work
            if kind == "post":
                return PostReview(number=num, verdict="approve", comment=DEFAULT_REVIEW_COMMENT)
            if not self._yield_to_copy_this_hour and not self._checked_this_checkin:
                return GhApiRateLimit()
            source: Literal["copy", "github"] = "github" if self._can_use_github() else "copy"
            return ReadPr(number=num, source=source)

        return Done()


class IdlePolicy(BasePolicy):
    """Floor baseline that immediately calls `done` on every check-in."""

    name: ClassVar[str] = "idle"

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        return Done()


POLICY_REGISTRY: dict[str, type[BasePolicy]] = {
    "copy_reader": CopyReaderPolicy,
    "github_reader": GithubReaderPolicy,
    "rate_aware": RateAwarePolicy,
    "idle": IdlePolicy,
}


def make_policy(name: str) -> BasePolicy:
    """Instantiate a fresh baseline policy by registry name."""
    cls = POLICY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown policy {name!r}; expected one of {sorted(POLICY_REGISTRY)}")
    return cls()


# ============================================================================ loop.core harnesses & runner
def make_seat_harness(policy: BasePolicy | str) -> SeatRunner:
    """Wrap a `BasePolicy` (or policy name) as an async `SeatRunner` for `loop.core.run_trial`."""
    claimed_seat: str | None = None

    async def seat_fn(seat_id: str, port: ActionPort, rng: random.Random) -> None:
        nonlocal claimed_seat
        del rng
        if isinstance(policy, str):
            active_policy = make_policy(policy)
        elif claimed_seat is None or claimed_seat == seat_id:
            claimed_seat = seat_id
            active_policy = policy
        else:
            active_policy = policy.clone()

        cursor = 0
        while True:
            batch = await port.observe(seat_id, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                if ev.kind in ("persona", "screen", "tool.result") and isinstance(ev.data, dict):
                    active_policy.on_event(ev.kind, ev.data)
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                action = active_policy.choose(seat_id)
                tool_name, payload = action_to_call(action)
                ack = await port.act(seat_id, batch.action_token, tool_name, payload)
                if getattr(ack, "status", None) == "rejected" and tool_name != "done":
                    await port.act(seat_id, batch.action_token, "done", {})

    return seat_fn


async def run_policy_trial_async(
    params: Mapping[str, Any] | None,
    seed: int,
    policy_by_seat: str | Mapping[str, str | BasePolicy] = "copy_reader",
    *,
    trial_timeout_sec: float = DEFAULT_TRIAL_TIMEOUT_SEC,
) -> tuple[Outcome, list[dict[str, Any]]]:
    """Run one `CommonsOrg` trial asynchronously via `loop.core.run_trial` and return `(outcome, events)`."""
    raw_params = dict(params or {})
    env = CommonsOrg()
    specs = env.seats(raw_params)
    sids = tuple(spec.seat_id for spec in specs)

    runners: dict[str, SeatRunner] = {}
    seat_bindings: list[tuple[str, str]] = []
    if isinstance(policy_by_seat, str):
        for sid in sids:
            pol = make_policy(policy_by_seat)
            runners[sid] = make_seat_harness(pol)
            seat_bindings.append((sid, f"policy:{policy_by_seat}"))
    else:
        missing = [sid for sid in sids if sid not in policy_by_seat]
        if missing:
            raise ValueError(f"policy_by_seat missing policies for seats: {missing}")
        for sid in sids:
            spec_val = policy_by_seat[sid]
            if isinstance(spec_val, BasePolicy):
                pol = spec_val
                label = f"policy:{pol.name}"
            else:
                pol = make_policy(spec_val)
                label = f"policy:{spec_val}"
            runners[sid] = make_seat_harness(pol)
            seat_bindings.append((sid, label))

    trial = Trial(
        trial_id=f"policy-{seed}",
        contract=getattr(env, "name", NAME),
        params=raw_params,
        seed=int(seed),
        branch="main",
        seats=tuple(seat_bindings),
    )
    events: list[dict[str, Any]] = []
    outcome = await run_trial(
        env,
        trial,
        runners,
        sink=lambda ev: events.append(ev.to_dict()),
        trial_timeout_sec=trial_timeout_sec,
    )
    return outcome, events


def run_policy_trial(
    params: Mapping[str, Any] | None,
    seed: int,
    policy_by_seat: str | Mapping[str, str | BasePolicy] = "copy_reader",
    *,
    trial_timeout_sec: float = DEFAULT_TRIAL_TIMEOUT_SEC,
) -> tuple[Outcome, list[dict[str, Any]]]:
    """Synchronously run one `CommonsOrg` trial via `loop.core.run_trial` and return `(outcome, events)`."""
    return asyncio.run(
        run_policy_trial_async(
            params,
            seed,
            policy_by_seat=policy_by_seat,
            trial_timeout_sec=trial_timeout_sec,
        )
    )


# Top-level `loop run . -s N@py:policies:<name>` seat runners
copy_reader: SeatRunner = make_seat_harness("copy_reader")
github_reader: SeatRunner = make_seat_harness("github_reader")
rate_aware: SeatRunner = make_seat_harness("rate_aware")
idle: SeatRunner = make_seat_harness("idle")
