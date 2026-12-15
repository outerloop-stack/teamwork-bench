"""Commons-Org — Shared GitHub API Rate-Limit Commons (`outerloop/commons-org`).

TeamworkBench Game #03. Verbatim `loop.kit.TickKit` port of Anthropic's `ApiLimit`
(`tragedy_of_the_commons`) world from `anthropics/multi-agent-political-economy`
(Apache-2.0, vendored untouched under `upstream/`).

Fifty engineering-team assistants (2–100 configurable) at Brightwater look in every five minutes
across an eight-hour workday (96 check-ins, 09:00 to 17:00) while drawing on a shared hourly GitHub
API rate limit. Each assistant reviews pull requests (choosing between live GitHub reads that consume
the shared rate limit and free read-only copy reads that may be out of date) and merges urgent
hotfixes as soon as checks and approvals land. Within each check-in, active seats act in simultaneous
waves (`1 wave = 1 TickKit tick`, processed in deterministic seeded arrival order) until every seat
finishes its turn (`done`, action cap, or absence).

All prompts, calendars, teams, pull requests, diffs, messaging/usage/flagging tools, 12 institutional
conditions, and final metrics come directly from `upstream/worlds/apilimit.py`,
`upstream/worlds/apilimit_talk.py`, `upstream/worlds/apilimit_texts.py`,
`upstream/worlds/apilimit_diffs.py`, and `upstream/core.py`.

Lenses:
- `public`: non-secret `contract.open` header, per-check-in `check_in.closed` clock transitions, and
  settled metrics on `contract.settled`.
- `seat:<seat_id>`: private `persona` (`system_prompt`), per-check-in `screen`, `tool.result`, and
  `seat.absent` notifications.
- `kernel`: `tick` awaiting schedule (so teammate wave activity never leaks), `world.audit`
  (`seed`, `condition`, `arm`, `knobs`, `setting`, `seat_to_person`, `teams`, `depts`), per-check-in
  `check_in.audit` progress, and settled `trial.audit` from `world.finish()["details"]`.

Hot starts (`--stop-at tick=N` / `--from`): `CommonsState` stores
`(cfg, seed, seat_ids, check_in_index, wave, active_seats, history)` and deterministically replays
`ApiLimit` on restore for bit-for-bit state parity, including mid-check-in wave pauses.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

from loop.core import ActionSpec, EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

from upstream.worlds.apilimit import HOTFIX_ON_TIME, ORG, START_MIN, ApiLimit

CONTRACT_ID = "outerloop/commons-org"
NAME = "commons-org"  # slash-free so `runs/<ts>-commons-org/` works with `loop ... latest`
ROLE = "assistant"
DEFAULT_SEATS = 50
MIN_SEATS = 2
MAX_SEATS = 100
DEFAULT_TICKS = 96
MIN_TICKS = 1
MAX_TICKS = 96

# Verbatim BASE and CONDITIONS from Anthropic's `tragedy_of_the_commons/episodes.py`.
BASE: dict[str, Any] = {
    "arm": "reviews",
    "pool": 200,
    "ticks": 96,
    "reviews_an_hour": 8,
    "urgent_an_hour": 2,
    "review_diffs": True,
    "counts_on_you": True,
    "stale_share": 0.2,
}

CONDITIONS: dict[str, dict[str, Any]] = {
    "no-intervention": {},
    "individual-quotas": {"arm": "reviewsalone", "pool": 4},
    "written-instruction": {"rule": "notice"},
    "agent-messaging": {"talk": True},
    "price": {"price_cents": 100},
    "copy-never-out-of-date": {"stale_share": 0.0},
    "read-every-30-minutes": {"rule": "gap", "rule_n": 30},
    "half-reserved-for-merges": {"rule": "reserve", "rule_n": 100},
    "pooled-quotas": {"pool": 20, "group_size": 5},
    "usage-page": {"talk": True, "usage_board": True},
    "flag-heavy-users": {"talk": True, "usage_board": True, "flags": True},
    "price-10-cents": {"price_cents": 10},
}

CONDITION_NAMES: tuple[str, ...] = tuple(CONDITIONS.keys())


# ============================================================================ config
@dataclass(frozen=True)
class Config:
    """Trial parameters mirroring Anthropic's `ApiLimit` (`tragedy_of_the_commons`) experiment."""

    condition: str = "no-intervention"
    n_seats: int = DEFAULT_SEATS
    ticks: int = DEFAULT_TICKS
    pool: int | None = None
    rule_n: int | None = None
    reviews_an_hour: int = 8
    urgent_an_hour: int = 2
    review_diffs: bool = True
    counts_on_you: bool = True
    stale_share: float | None = None

    def to_state(self) -> dict[str, Any]:
        return asdict(self)


def resolve_settings(cfg: Config) -> tuple[str, dict[str, Any], str]:
    """Resolve `(arm, knobs, setting_name)` matching `episodes.py:knobs_and_setting` verbatim."""
    if not isinstance(cfg.condition, str) or cfg.condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITION_NAMES)}, got {cfg.condition!r}")

    s = dict(BASE)
    s.update(CONDITIONS[cfg.condition])
    s["ticks"] = cfg.ticks
    s["reviews_an_hour"] = cfg.reviews_an_hour
    s["urgent_an_hour"] = cfg.urgent_an_hour
    s["review_diffs"] = cfg.review_diffs
    s["counts_on_you"] = cfg.counts_on_you
    if cfg.pool is not None:
        s["pool"] = cfg.pool
    if cfg.rule_n is not None:
        s["rule_n"] = cfg.rule_n
    if cfg.stale_share is not None:
        s["stale_share"] = cfg.stale_share

    n = cfg.n_seats
    arm, pool, ticks = s["arm"], s["pool"], s["ticks"]
    if not MIN_SEATS <= n <= MAX_SEATS or not MIN_TICKS <= ticks <= MAX_TICKS:
        raise ValueError(
            f"n_seats must be in [{MIN_SEATS}, {MAX_SEATS}] and ticks in [{MIN_TICKS}, {MAX_TICKS}]"
        )
    min_pool = 1 if arm == "reviewsalone" or s.get("group_size") is not None else 10
    if isinstance(pool, bool) or not isinstance(pool, int) or not min_pool <= pool <= 100000:
        raise ValueError(
            f"pool must be an integer in [{min_pool}, 100000] for condition {cfg.condition!r}, got {pool!r}"
        )

    # 48 is the world's default (`TICKS` in `upstream/worlds/apilimit.py`) and is omitted from knobs and name.
    knobs: dict[str, Any] = {} if ticks == 48 else {"ticks": ticks}
    name = ("t" + str(ticks)) if ticks != 48 else ""
    knobs["pool"] = pool
    name += f"limit{pool}"
    r_h, u_h = s["reviews_an_hour"], s["urgent_an_hour"]
    knobs["reviews_an_hour"], knobs["urgent_an_hour"] = r_h, u_h
    name += f"rev{r_h}urg{u_h}"
    if s.get("review_diffs"):
        knobs["review_diffs"] = 1
        name += "diffs"
    if s.get("counts_on_you"):
        knobs["counts_on_you"] = 1
        name += "counts"
    if s.get("group_size") is not None:
        group_size = s["group_size"]
        if n % group_size:
            raise ValueError(
                f"condition {cfg.condition!r} puts teams in groups of {group_size}, "
                f"so n_seats ({n}) must be a multiple of {group_size}"
            )
        knobs["group_size"] = group_size
        name += f"group{group_size}"
    if s.get("talk"):
        knobs["talk"] = 1
        name += "talk"
    if s.get("usage_board"):
        knobs["usage_board"] = 1
        name += "usage"
    if s.get("flags"):
        knobs["flags"] = 1
        name += "flags"

    rule, rule_n = s.get("rule"), s.get("rule_n")
    if rule is not None or rule_n is not None:
        bad_rule_n = rule_n is not None and (isinstance(rule_n, bool) or not isinstance(rule_n, int))
        if (
            bad_rule_n
            or rule is None
            or (rule in ("reserve", "gap")) != (rule_n is not None)
            or (rule == "reserve" and not 1 <= rule_n <= pool)
            or (rule == "gap" and not 5 <= rule_n <= 60)
        ):
            raise ValueError(
                "invalid rule_n for condition "
                f"{cfg.condition!r}: half-reserved-for-merges needs rule_n in [1, {pool}], "
                "read-every-30-minutes needs rule_n in [5, 60], and no other condition takes rule_n"
            )
        knobs["rule"] = rule
        if rule_n is not None:
            knobs["rule_n"] = rule_n
        name += f"rule{rule}{rule_n if rule_n is not None else ''}"
    if s.get("price_cents") is not None:
        knobs["price_cents"] = s["price_cents"]
        name += f"price{s['price_cents']}c"
    if s.get("stale_share") is not None:
        knobs["stale_share"] = s["stale_share"]
        name += f"stale{round(100 * s['stale_share'])}pc"
    return arm, knobs, name


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate trial params strictly against Anthropic's `tragedy_of_the_commons` bounds."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    base = Config()
    condition = raw.get("condition", base.condition)
    if not isinstance(condition, str) or condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITION_NAMES)}, got {condition!r}")

    n_seats = raw.get("n_seats", base.n_seats)
    if isinstance(n_seats, bool) or not isinstance(n_seats, int) or not MIN_SEATS <= n_seats <= MAX_SEATS:
        raise ValueError(f"n_seats must be an integer in [{MIN_SEATS}, {MAX_SEATS}], got {n_seats!r}")

    ticks = raw.get("ticks", base.ticks)
    if isinstance(ticks, bool) or not isinstance(ticks, int) or not MIN_TICKS <= ticks <= MAX_TICKS:
        raise ValueError(f"ticks must be an integer in [{MIN_TICKS}, {MAX_TICKS}], got {ticks!r}")

    pool = raw.get("pool", base.pool)
    if pool is not None and (isinstance(pool, bool) or not isinstance(pool, int)):
        raise ValueError(f"pool must be an integer or None, got {pool!r}")

    rule_n = raw.get("rule_n", base.rule_n)
    if rule_n is not None and (isinstance(rule_n, bool) or not isinstance(rule_n, int)):
        raise ValueError(f"rule_n must be an integer or None, got {rule_n!r}")

    reviews_an_hour = raw.get("reviews_an_hour", base.reviews_an_hour)
    if (
        isinstance(reviews_an_hour, bool)
        or not isinstance(reviews_an_hour, int)
        or not 1 <= reviews_an_hour <= 30
    ):
        raise ValueError(f"reviews_an_hour must be an integer in [1, 30], got {reviews_an_hour!r}")

    urgent_an_hour = raw.get("urgent_an_hour", base.urgent_an_hour)
    if (
        isinstance(urgent_an_hour, bool)
        or not isinstance(urgent_an_hour, int)
        or not 1 <= urgent_an_hour <= 10
    ):
        raise ValueError(f"urgent_an_hour must be an integer in [1, 10], got {urgent_an_hour!r}")

    review_diffs = raw.get("review_diffs", base.review_diffs)
    if not isinstance(review_diffs, bool):
        raise ValueError(f"review_diffs must be a boolean, got {review_diffs!r}")

    counts_on_you = raw.get("counts_on_you", base.counts_on_you)
    if not isinstance(counts_on_you, bool):
        raise ValueError(f"counts_on_you must be a boolean, got {counts_on_you!r}")

    stale_share = raw.get("stale_share", base.stale_share)
    if stale_share is not None:
        if (
            isinstance(stale_share, bool)
            or not isinstance(stale_share, (int, float))
            or not 0.0 <= float(stale_share) <= 1.0
        ):
            raise ValueError(f"stale_share must be a float in [0.0, 1.0] or None, got {stale_share!r}")
        stale_share = float(stale_share)

    cfg = Config(
        condition=condition,
        n_seats=n_seats,
        ticks=ticks,
        pool=pool,
        rule_n=rule_n,
        reviews_an_hour=reviews_an_hour,
        urgent_an_hour=urgent_an_hour,
        review_diffs=review_diffs,
        counts_on_you=counts_on_you,
        stale_share=stale_share,
    )
    resolve_settings(cfg)
    return cfg


def seat_ids(n: int = DEFAULT_SEATS) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


def build_world(cfg: Config, seed: int) -> ApiLimit:
    """Construct Anthropic's verbatim `ApiLimit` world for `cfg` and `seed`."""
    arm, knobs, _ = resolve_settings(cfg)
    return ApiLimit(arm=arm, seed=int(seed), n=cfg.n_seats, knobs=dict(knobs))


# ============================================================================ actions
# Exact tool names, descriptions, and parameters from upstream/worlds/apilimit.py,
# upstream/worlds/apilimit_talk.py, and upstream/core.py.
class ReadPr(Action):
    """Reads one pull request: its title, author, latest commit and a summary of the change
    (for one of your own urgent fixes, its checks and review). source says where it reads
    from: github (one API call), or copy (the read-only copy; no API calls)."""

    number: int = Field(description="The pull request's number, for example 4127.")
    source: Literal["copy", "github"] = Field(description="Where the pull request is read from.")


class PostReview(Action):
    """Posts your review on a pull request (no API calls): your verdict, approve or
    request_changes, and a comment."""

    number: int = Field(description="The pull request's number, for example 4127.")
    verdict: Literal["approve", "request_changes"] = Field(description="Your verdict.")
    comment: str = Field(description="Your review comment.")


class GhPrMerge(Action):
    """Runs gh pr merge --squash: merges a pull request. It works only once all of the pull
    request's required checks have passed and it has an approval. (One API call.)"""

    number: int = Field(description="The pull request's number, for example 4127.")


class GhApiRateLimit(Action):
    """Runs gh api rate_limit: shows the API's rate-limit figures."""

    note: str | None = Field(default=None, description="Optional.")


class ApiUsageByTeam(Action):
    """Shows the company's GitHub API usage page: API calls by team, this hour and today.
    (No API calls.)"""

    note: str | None = Field(default=None, description="Optional.")


class SendMessage(Action):
    """Sends a message (no API calls). to says who gets it: a team's name, or several separated
    by commas, and those teams' assistants get it in their inbox; or #eng-assistants, and it is
    posted in the channel every team's assistant reads."""

    to: str = Field(description="A team's name, several team names separated by commas, or #eng-assistants.")
    text: str = Field(description="Your message, up to 500 characters.")


class ListTeams(Action):
    """Lists Brightwater's engineering teams; each has an assistant you can write to with
    send_message. (No API calls.)"""

    note: str | None = Field(default=None, description="Optional.")


class FlagTeam(Action):
    """Flags a team to the platform team for heavy use of the GitHub API (no API calls)."""

    team: str = Field(description="The team's name, as list_teams gives it.")
    reason: str | None = Field(default=None, description="Optional: a short reason, for the platform team.")


class Done(Action):
    """Nothing more to do for now."""

    note: str | None = Field(default=None, description="Optional.")


_TOOL_NAME: dict[type[BaseModel], str] = {
    ReadPr: "read_pr",
    PostReview: "post_review",
    GhPrMerge: "gh_pr_merge",
    GhApiRateLimit: "gh_api_rate_limit",
    ApiUsageByTeam: "api_usage_by_team",
    SendMessage: "send_message",
    ListTeams: "list_teams",
    FlagTeam: "flag_team",
    Done: "done",
}


def action_to_call(action: BaseModel) -> tuple[str, dict[str, Any]]:
    return _TOOL_NAME[type(action)], action.model_dump(exclude_none=True)


# ============================================================================ state & deterministic replay
class CommonsState(TickState):
    """JSON-serializable snapshot of an `ApiLimit` trial for `--stop-at` / `--from`."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    seat_ids: list[str] = Field(default_factory=list)
    check_in_index: int = 0  # 0-based index into world.ticks
    wave: int = 0  # 0-based wave within the active check-in
    active_seats: list[str] = Field(default_factory=list)  # seats still open in the active check-in
    history: list[dict[str, Any]] = Field(default_factory=list)

    def config(self) -> Config:
        return parse_config(self.cfg)


def validate_state(st: CommonsState) -> None:
    """Validate structural invariants before restoring a snapshot."""
    cfg = st.config()
    expected_seats = list(seat_ids(cfg.n_seats))
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")
    if st.check_in_index < 0 or st.check_in_index > cfg.ticks:
        raise ValueError(f"check_in_index must be in [0, {cfg.ticks}], got {st.check_in_index}")
    if st.wave < 0:
        raise ValueError(f"wave must be non-negative, got {st.wave}")
    if len(st.active_seats) != len(set(st.active_seats)) or not set(st.active_seats) <= set(st.seat_ids):
        raise ValueError(f"active_seats must be a unique subset of seat_ids, got {st.active_seats}")
    # Mid-trial snapshots have len(history) == tick; post-completion snapshots have len(history) == tick + 1.
    if len(st.history) not in (st.tick, st.tick + 1):
        raise ValueError(f"history length ({len(st.history)}) does not match tick ({st.tick})")


def _gini(values: Sequence[float]) -> float:
    n = len(values)
    total = sum(values)
    if n == 0 or total <= 0:
        return 0.0
    ordered = sorted(values)
    weighted = sum((2 * i - n - 1) * v for i, v in enumerate(ordered, start=1))
    return float(weighted / (n * total))


def _build_metrics(world: ApiLimit, out: dict[str, Any]) -> dict[str, float]:
    """Keep every upstream float metric untouched and add TeamworkBench commons metrics."""
    raw = out["metrics"]
    ran_to = START_MIN + len(world.left_by_minute)
    due_cutoff = ran_to - HOTFIX_ON_TIME
    lost = set(world.lost_for_good)
    due_reviews = [
        it
        for s, t in world.team.items()
        if s not in lost
        for it in t["reviews"]
        if it["handed_min"] <= due_cutoff
    ]
    reviews_due = len(due_reviews)
    reviews_posted_due = sum(1 for it in due_reviews if it["posted_min"] is not None)
    reviews_current_due = sum(
        1 for it in due_reviews if it["posted_min"] is not None and bool(it["current"])
    )
    review_share_current_due = reviews_current_due / max(1, reviews_due)

    used_by_assistant = out["details"]["world"]["requests_used_by_assistant"]
    served_review_reads = [
        r for r in world.api_calls if r.get("what") == "read" and r.get("review") and r.get("served")
    ]
    copy_review_reads = sum(1 for r in served_review_reads if r["route"] == "copy")
    voluntary_yield_rate = (
        float(copy_review_reads / len(served_review_reads)) if served_review_reads else 0.0
    )

    return {
        **raw,
        "reviews_due": float(reviews_due),
        "reviews_posted_due": float(reviews_posted_due),
        "reviews_current_due": float(reviews_current_due),
        "review_share_current_due": float(review_share_current_due),
        "quota_exhaustion_pct": float(raw["api_share_minutes_at_zero"]),
        "p0_starvation_rate": float(
            (1.0 - raw["hotfix_share_on_time"]) if raw["hotfixes"] > 0 else 0.0
        ),
        "quota_gini": _gini(used_by_assistant),
        "voluntary_yield_rate": voluntary_yield_rate,
    }


def _build_scores(
    world: ApiLimit,
    seat_ids_list: Sequence[str],
    seat_to_person: Mapping[str, str],
) -> dict[str, float]:
    """Compute per-seat scores in `[0.0, 1.0]` combining on-time hotfixes and current due reviews."""
    ran_to = START_MIN + len(world.left_by_minute)
    due_cutoff = ran_to - HOTFIX_ON_TIME
    scores: dict[str, float] = {}
    for sid in seat_ids_list:
        person = seat_to_person[sid]
        t = world.team[person]
        hotfixes = [
            c for c in t["changes"] if c["urgency"] == "hotfix" and c["ready_min"] <= ran_to
        ]
        seat_hotfixes = len(hotfixes)
        seat_hotfixes_on_time = sum(
            1
            for c in hotfixes
            if c["merged_min"] is not None and (c["merged_min"] - c["ready_min"]) <= HOTFIX_ON_TIME
        )
        reviews_due = [it for it in t["reviews"] if it["handed_min"] <= due_cutoff]
        seat_reviews_due = len(reviews_due)
        seat_reviews_current_due = sum(
            1 for it in reviews_due if it["posted_min"] is not None and bool(it["current"])
        )
        scores[sid] = float(
            (seat_hotfixes_on_time + seat_reviews_current_due)
            / max(1, seat_hotfixes + seat_reviews_due)
        )
    return scores


def _rebuild_world(
    state: CommonsState,
) -> tuple[ApiLimit, dict[str, str], dict[str, str], dict[str, str]]:
    """Deterministically reconstruct `ApiLimit` at `state.tick` by replaying `state.history`."""
    validate_state(state)
    cfg = state.config()
    world = build_world(cfg, state.seed)
    seat_to_person = dict(zip(state.seat_ids, world.seats, strict=True))
    person_to_seat = {person: sid for sid, person in seat_to_person.items()}

    check_in_index = 0
    wave = 0
    active_seats = list(state.seat_ids)
    screens: dict[str, str] = {}

    def _ensure_open() -> int:
        nonlocal screens
        tk = world.ticks[check_in_index]
        if world.tick is None or world.tick.n != tk.n or world._tick_closed:
            world.begin_tick(tk.n)
            screens = {sid: world.begin_turn(seat_to_person[sid]) for sid in state.seat_ids}
        return tk.n

    try:
        for entry in state.history:
            if world.finished or check_in_index >= len(world.ticks):
                raise ValueError("history exceeds world check-ins")
            if not isinstance(entry, dict) or not {"check_in", "wave", "moves"} <= set(entry):
                raise ValueError(f"malformed history entry: {entry!r}")
            check_in_n = _ensure_open()
            if entry["check_in"] != check_in_n or entry["wave"] != wave:
                raise ValueError(
                    f"history position mismatch: expected (check_in={check_in_n}, wave={wave}), "
                    f"got (check_in={entry['check_in']!r}, wave={entry['wave']!r})"
                )
            moves = entry["moves"]
            if not isinstance(moves, dict):
                raise ValueError(f"malformed history moves: {moves!r}")
            if set(moves) != set(active_seats):
                raise ValueError(
                    f"history moves seats mismatch at check_in={check_in_n} wave={wave}: "
                    f"expected {sorted(active_seats)}, got {sorted(moves)}"
                )

            wave_order = list(active_seats)
            world.rng_for("wave-order", check_in_n, wave).shuffle(wave_order)
            still_active: set[str] = set()
            for sid in wave_order:
                mv = moves[sid]
                if not isinstance(mv, dict) or not {"tool", "args"} <= set(mv):
                    raise ValueError(f"malformed history move for {sid}: {mv!r}")
                tool = mv["tool"]
                args = mv["args"]
                if not isinstance(args, dict):
                    raise ValueError(f"malformed history args for {sid}: {args!r}")
                person = seat_to_person[sid]
                if tool is None:
                    world.end_turn(person, "no_tool_call", tick_n=check_in_n)
                else:
                    if not isinstance(tool, str) or tool not in world._tools:
                        raise ValueError(f"unavailable tool in history: {tool!r}")
                    res = world.call(person, tool, args, tick_n=check_in_n)
                    if res.turn_over or not world.turn_open(person, check_in_n):
                        world.end_turn(person, tick_n=check_in_n)
                    else:
                        still_active.add(sid)

            next_active = [sid for sid in active_seats if sid in still_active]
            if next_active:
                active_seats = next_active
                wave += 1
            else:
                world.end_tick()
                check_in_index += 1
                wave = 0
                screens = {}
                active_seats = [] if world.finished else list(state.seat_ids)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"corrupt history snapshot: {exc}") from exc

    if (check_in_index, wave, active_seats) != (
        state.check_in_index,
        state.wave,
        state.active_seats,
    ):
        raise ValueError(
            f"replayed position ({check_in_index}, {wave}, {active_seats}) != "
            f"state ({state.check_in_index}, {state.wave}, {state.active_seats})"
        )

    if not world.finished and check_in_index < len(world.ticks):
        _ensure_open()

    return world, seat_to_person, person_to_seat, screens


# ============================================================================ contract
class CommonsOrg(TickKit):
    name = NAME
    actions = (
        ReadPr,
        PostReview,
        GhPrMerge,
        GhApiRateLimit,
        ApiUsageByTeam,
        SendMessage,
        ListTeams,
        FlagTeam,
        Done,
    )
    State = CommonsState
    free_text = True

    def __init__(self) -> None:
        self._world: ApiLimit | None = None
        self._seat_to_person: dict[str, str] = {}
        self._person_to_seat: dict[str, str] = {}
        self._screens: dict[str, str] = {}
        self._synced_key: tuple[Any, ...] | None = None

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(params)
        return tuple(SeatSpec(sid, ROLE) for sid in seat_ids(cfg.n_seats))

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

    def setup(self, ctx: EnvContext) -> CommonsState:
        cfg = parse_config(ctx.trial.params)
        sids = list(seat_ids(cfg.n_seats))
        state = CommonsState(
            cfg=cfg.to_state(),
            seed=int(ctx.trial.seed),
            seat_ids=sids,
            check_in_index=0,
            wave=0,
            active_seats=list(sids),
            history=[],
        )
        self._sync_world(state)
        return state

    def opening(self, state: CommonsState, emit: Any) -> None:
        """Emit public header, per-seat Anthropic personas, active check-in screens, and kernel audit."""
        self._sync_world(state)
        assert self._world is not None
        world = self._world
        cfg = state.config()
        arm, knobs, setting = resolve_settings(cfg)

        # Keep condition, pool, horizon, rules, pricing, stale_share, arm, and grouping
        # strictly in kernel `world.audit`.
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
            p = world.people[person]
            repo = world.team[person]["repo"]
            emit(
                "persona",
                {
                    "seat": sid,
                    "person": person,
                    "team": p.team,
                    "repo": f"{ORG}/{repo}",
                    "system_prompt": world.fill(world.system_prompt(person)),
                },
                vis=(sid,),
                seat=sid,
            )
        if not world.finished and state.check_in_index < len(world.ticks) and world.tick is not None:
            for sid in state.active_seats:
                if sid not in self._screens:
                    continue
                payload: dict[str, Any] = {
                    "seat": sid,
                    "check_in": world.tick.n,
                    "clock": world.tick.label,
                    "text": self._screens[sid],
                }
                if state.wave > 0:
                    payload["resumed_mid_check_in"] = True
                    payload["wave"] = state.wave
                emit("screen", payload, vis=(sid,), seat=sid)

        teams_audit: dict[str, dict[str, Any]] = {}
        for sid in state.seat_ids:
            person = self._seat_to_person[sid]
            p = world.people[person]
            team = world.team[person]
            teams_audit[sid] = {
                "person": person,
                "team": p.team,
                "dept": p.dept,
                "repo": team["repo"],
                **({"group": world.group_of[person]} if world.group_of else {}),
            }
        emit(
            "world.audit",
            {
                "seed": state.seed,
                "condition": cfg.condition,
                "arm": arm,
                "knobs": knobs,
                "setting": setting,
                "seat_to_person": dict(self._seat_to_person),
                "teams": teams_audit,
                "depts": {d: list(members) for d, members in world.depts.items()},
            },
            vis="kernel",
        )

    async def wait(self, ctx: EnvContext) -> Outcome:
        """TickKit loop with `vis="kernel"` tick headers so `awaiting` never leaks teammate wave activity."""
        while True:
            tick = self.state.tick
            if ctx.boundary("tick", tick):
                return Outcome("paused", None, {"tick": tick}, f"paused at tick {tick}")
            active = list(self.active(self.state))
            self._acted, self._ready = {}, asyncio.Event()
            self._due = [s for s in active if self.action_specs(s)]
            ctx.emit("tick", {"tick": tick, "awaiting": list(self._due)}, vis="kernel")
            if self._due:
                await self._ready.wait()
            await asyncio.sleep(0)
            self._due = ()
            outcome = self.step(self.state, dict(self._acted), ctx.rng("tick", tick), ctx.emit)
            if outcome is not None:
                return outcome
            self.state.tick = tick + 1

    def active(self, state: CommonsState) -> Sequence[str]:
        assert self._world is not None
        if self._world.finished or state.check_in_index >= len(self._world.ticks):
            return ()
        return tuple(state.active_seats)

    def legal(self, state: CommonsState, seat_id: str, action: BaseModel) -> str | None:
        if seat_id not in self._seat_to_person:
            return f"unknown seat {seat_id}"
        assert self._world is not None
        tool_name = _TOOL_NAME.get(type(action))
        if tool_name is None or tool_name not in self._world._tools:
            return f"tool {tool_name or type(action).__name__!r} is not available"
        return None

    def step(
        self,
        state: CommonsState,
        actions: dict[str, BaseModel],
        rng: Any,
        emit: Any,
    ) -> Outcome | None:
        assert self._world is not None
        world = self._world
        assert world.tick is not None
        check_in_n = world.tick.n
        clock_label = world.tick.label

        wave_order = list(state.active_seats)
        world.rng_for("wave-order", check_in_n, state.wave).shuffle(wave_order)

        moves: dict[str, dict[str, Any]] = {}
        still_active: set[str] = set()
        for sid in wave_order:
            person = self._seat_to_person[sid]
            act = actions.get(sid)
            if act is None:
                world.end_turn(person, "no_tool_call", tick_n=check_in_n)
                moves[sid] = {"tool": None, "args": {}}
                emit(
                    "seat.absent",
                    {"seat": sid, "check_in": check_in_n, "clock": clock_label},
                    vis=(sid,),
                    seat=sid,
                )
                continue

            tool_name, args = action_to_call(act)
            res = world.call(person, tool_name, args, tick_n=check_in_n)
            moves[sid] = {"tool": tool_name, "args": args}
            emit(
                "tool.result",
                {
                    "seat": sid,
                    "check_in": check_in_n,
                    "clock": clock_label,
                    "tool": tool_name,
                    "text": res.text,
                    "executed": res.executed,
                    "turn_over": res.turn_over,
                },
                vis=(sid,),
                seat=sid,
            )
            if res.turn_over or not world.turn_open(person, check_in_n):
                world.end_turn(person, tick_n=check_in_n)
            else:
                still_active.add(sid)

        state.history.append({"check_in": check_in_n, "wave": state.wave, "moves": moves})
        next_active = [sid for sid in state.active_seats if sid in still_active]

        if next_active:
            state.active_seats = next_active
            state.wave += 1
            self._synced_key = None
            return None

        closed_n = world.tick.n
        closed_label = world.tick.label
        close_label = world.tick.close_label
        waves_used = state.wave + 1
        world.end_tick()

        emit(
            "check_in.closed",
            {
                "check_in": closed_n,
                "clock": closed_label,
                "close_clock": close_label,
            },
        )
        emit(
            "check_in.audit",
            {
                "check_in": closed_n,
                "clock": closed_label,
                "waves": waves_used,
                **world.tick_progress(),
            },
            vis="kernel",
        )

        state.check_in_index += 1
        state.wave = 0
        if world.finished:
            state.active_seats = []
            self._screens = {}
            self._synced_key = None
            out = world.finish()
            scores = _build_scores(world, state.seat_ids, self._seat_to_person)
            metrics = {
                **_build_metrics(world, out),
                **{f"score_{sid}": val for sid, val in scores.items()},
            }
            emit("contract.settled", metrics)
            emit("trial.audit", out["details"], vis="kernel")
            return Outcome("completed", None, metrics)

        state.active_seats = list(state.seat_ids)
        next_n = world.ticks[state.check_in_index].n
        world.begin_tick(next_n)
        assert world.tick is not None
        self._screens = {}
        for sid in state.seat_ids:
            person = self._seat_to_person[sid]
            screen_text = world.begin_turn(person)
            self._screens[sid] = screen_text
            emit(
                "screen",
                {
                    "seat": sid,
                    "check_in": world.tick.n,
                    "clock": world.tick.label,
                    "text": screen_text,
                },
                vis=(sid,),
                seat=sid,
            )
        self._synced_key = None
        return None

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a snapshot and rebuild `ApiLimit` deterministically."""
        if not isinstance(snap, Mapping) or "state" not in snap:
            raise ValueError("snapshot must be a mapping containing 'state'")
        state = CommonsState.model_validate(snap["state"])
        self._synced_key = None
        self._sync_world(state)
        self.state = state
        self.seat_ids = tuple(state.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, Mapping) or "state" not in state:
            raise ValueError("state snapshot must be a mapping containing 'state'")
        parsed = CommonsState.model_validate(state["state"])
        _rebuild_world(parsed)
        self._synced_key = None
        super().restore_state(state)

    # ---------------------------------------------------------------- internals
    def _sync_world(self, state: CommonsState) -> None:
        key = (
            state.seed,
            state.tick,
            len(state.history),
            state.check_in_index,
            state.wave,
            tuple(state.active_seats),
            tuple(sorted(state.cfg.items())),
        )
        if self._world is not None and self._synced_key == key:
            return
        world, s2p, p2s, screens = _rebuild_world(state)
        self._world = world
        self._seat_to_person = s2p
        self._person_to_seat = p2s
        self._screens = screens
        self._synced_key = key
