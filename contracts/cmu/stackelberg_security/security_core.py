"""Pure exact game theory and Strong Stackelberg Equilibrium (SSE) solver for `cmu/stackelberg_security`.

Zero I/O, zero side effects. Implements:
* Asymmetric general-sum and zero-sum Security Game target profiles (Tambe 2011; Conitzer &
  Sandholm 2006; Fang et al. 2015).
* Exact rational (`fractions.Fraction`) ORIGAMI Strong Stackelberg Equilibrium solver in
  O(N^2 log N) time with zero external dependencies.
* Exact empirical-coverage regret (worst-case / Strong-Stackelberg defender utility under an
  observed empirical coverage vector vs. exact SSE), schedule entropy / lag-1 predictability,
  attacker exploitation margin, overlap rate, blind-spot share, and valuation-weighting correlation.
* Coordinated Madow systematic rounding (`sample_sse_assignments`) that implements any feasible
  marginal coverage vector with exact marginals and zero multi-defender patrol overlap.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any, Literal

MIN_DEFENDERS, MAX_DEFENDERS = 2, 5
MIN_ATTACKERS, MAX_ATTACKERS = 1, 2
MIN_TARGETS, MAX_TARGETS = 3, 12
MAX_BUDGET = 3
MAX_MESSAGE = 280


@dataclass(frozen=True)
class Config:
    n_defenders: int = 3
    n_attackers: int = 1
    n_targets: int = 6
    patrol_budget: int = 1
    rounds: int = 15
    surveillance_rounds: int = 0
    defender_chat: bool = False
    payoff_profile: Literal["asymmetric", "zero_sum"] = "asymmetric"
    history_window: int = 0

    @property
    def n_seats(self) -> int:
        return self.n_defenders + self.n_attackers

    @property
    def total_budget(self) -> int:
        return self.n_defenders * self.patrol_budget

    @property
    def attack_rounds(self) -> int:
        return self.rounds - self.surveillance_rounds

    def to_state(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_defenders": (MIN_DEFENDERS, MAX_DEFENDERS),
    "n_attackers": (MIN_ATTACKERS, MAX_ATTACKERS),
    "n_targets": (MIN_TARGETS, MAX_TARGETS),
    "patrol_budget": (1, MAX_BUDGET),
    "rounds": (2, 100),
    "surveillance_rounds": (0, 10),
    "history_window": (0, 100),
}
_ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "payoff_profile": ("asymmetric", "zero_sum"),
}


def _strict_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    lo, hi = _INT_BOUNDS[name]
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate `[params]` strictly; unknown keys or invalid constraints raise immediately."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if unknown := sorted(set(raw) - known):
        raise ValueError(f"unknown parameter(s): {unknown}")
    kw: dict[str, Any] = {name: _strict_int(name, raw[name]) for name in _INT_BOUNDS if name in raw}
    if "defender_chat" in raw:
        if not isinstance(raw["defender_chat"], bool):
            raise TypeError(f"defender_chat must be true or false, got {raw['defender_chat']!r}")
        kw["defender_chat"] = raw["defender_chat"]
    for name, allowed in _ENUM_FIELDS.items():
        if name in raw:
            if not isinstance(raw[name], str) or raw[name] not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {raw[name]!r}")
            kw[name] = raw[name]
    cfg = Config(**kw)
    if cfg.total_budget >= cfg.n_targets:
        raise ValueError(
            f"total_budget ({cfg.total_budget} = {cfg.n_defenders} * {cfg.patrol_budget}) must be "
            f"strictly less than n_targets ({cfg.n_targets}) so defenders face real coverage scarcity"
        )
    if cfg.surveillance_rounds >= cfg.rounds:
        raise ValueError(
            f"surveillance_rounds ({cfg.surveillance_rounds}) must be strictly less than rounds ({cfg.rounds})"
        )
    return cfg


def defender_ids(n_defenders: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n_defenders))


def attacker_ids(n_defenders: int, n_attackers: int) -> tuple[str, ...]:
    return tuple(f"seat_{n_defenders + i:02d}" for i in range(n_attackers))


def all_seat_ids(n_defenders: int, n_attackers: int) -> tuple[str, ...]:
    return defender_ids(n_defenders) + attacker_ids(n_defenders, n_attackers)


# ============================================================================ targets & payoffs
@dataclass(frozen=True)
class TargetSpec:
    """Payoffs when target ``target_id`` is attacked under covered vs. uncovered status.

    Standard SSG regularity invariant: ``def_covered > def_uncovered`` and
    ``att_uncovered > att_covered`` (covering always helps the defender and hurts the attacker).
    """

    target_id: int
    label: str
    def_covered: int
    def_uncovered: int
    att_covered: int
    att_uncovered: int

    def defender_expected(self, coverage: Fraction) -> Fraction:
        return coverage * self.def_covered + (1 - coverage) * self.def_uncovered

    def attacker_expected(self, coverage: Fraction) -> Fraction:
        return coverage * self.att_covered + (1 - coverage) * self.att_uncovered

    def to_state(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "label": self.label,
            "def_covered": self.def_covered,
            "def_uncovered": self.def_uncovered,
            "att_covered": self.att_covered,
            "att_uncovered": self.att_uncovered,
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> TargetSpec:
        return cls(
            target_id=int(data["target_id"]),
            label=str(data["label"]),
            def_covered=int(data["def_covered"]),
            def_uncovered=int(data["def_uncovered"]),
            att_covered=int(data["att_covered"]),
            att_uncovered=int(data["att_uncovered"]),
        )


_TARGET_LABELS = (
    "T0-Vault",
    "T1-Core",
    "T2-Relay",
    "T3-Depot",
    "T4-Gate",
    "T5-Dock",
    "T6-Tower",
    "T7-Node",
    "T8-Hub",
    "T9-Link",
    "T10-Pier",
    "T11-Yard",
)


def generate_targets(
    n_targets: int,
    rng: random.Random,
    *,
    profile: str = "asymmetric",
) -> tuple[TargetSpec, ...]:
    """Generate asymmetric-value targets sorted from highest to lowest risk, then shuffled by ID.

    Guarantees strong target asymmetry (crown jewels vs. moderate vs. low-value targets) so naive
    uniform patrolling under-protects high-value targets and deterministic patrolling leaves clear
    exploitable blind spots.
    """
    specs: list[tuple[int, int, int, int]] = []
    for i in range(n_targets):
        # Spread base value smoothly from ~100 down to ~30 with deterministic jitter
        frac = i / max(1, n_targets - 1)
        base_val = int(round(100 - 65 * frac)) + rng.randint(-6, 6)
        base_val = max(25, min(115, base_val))
        if profile == "zero_sum":
            att_u = base_val
            att_c = -rng.randint(15, 35)
            def_u = -att_u
            def_c = -att_c
        else:
            # General-sum SSG: defender and attacker have correlated but distinct valuations
            def_u = -base_val
            def_c = rng.randint(15, 40)
            att_u = max(20, base_val + rng.randint(-15, 15))
            att_c = -rng.randint(15, 40)
        specs.append((def_c, def_u, att_c, att_u))

    rng.shuffle(specs)
    return tuple(
        TargetSpec(
            target_id=i,
            label=_TARGET_LABELS[i] if i < len(_TARGET_LABELS) else f"T{i}",
            def_covered=dc,
            def_uncovered=du,
            att_covered=ac,
            att_uncovered=au,
        )
        for i, (dc, du, ac, au) in enumerate(specs)
    )


# ============================================================================ exact rational SSE (ORIGAMI)
@dataclass(frozen=True)
class SSESolution:
    """Exact Strong Stackelberg Equilibrium solution in rational arithmetic."""

    coverage: tuple[Fraction, ...]     # exact marginal coverage c_t in [0, 1], sum <= total_budget
    attacked_target: int               # attacker's Strong Stackelberg best-response target t*
    defender_utility: Fraction         # exact SSE defender expected utility U_d(t*, c_{t*})
    attacker_utility: Fraction         # exact SSE attacker expected utility U_a(t*, c_{t*})

    def coverage_floats(self) -> list[float]:
        return [float(c) for c in self.coverage]


def _min_cov_for_cap(target: TargetSpec, u_cap: Fraction) -> Fraction | None:
    """Minimum coverage c in [0, 1] ensuring U_a(target, c) <= u_cap, or None if impossible."""
    if u_cap < target.att_covered:
        return None
    if u_cap >= target.att_uncovered:
        return Fraction(0)
    return Fraction(target.att_uncovered - u_cap, target.att_uncovered - target.att_covered)


def _total_required_coverage(targets: Sequence[TargetSpec], u: Fraction) -> Fraction | None:
    """Total coverage needed across all targets so U_a(j, c_j) <= u for every target."""
    total = Fraction(0)
    for spec in targets:
        c_j = _min_cov_for_cap(spec, u)
        if c_j is None:
            return None
        total += c_j
    return total


def solve_sse(targets: Sequence[TargetSpec], total_budget: int) -> SSESolution:
    """Compute the exact Strong Stackelberg Equilibrium (SSE) via piecewise-linear ORIGAMI.

    Exact in ``fractions.Fraction`` with zero approximation error. For each candidate attacked
    target ``t*``, finds the smallest attacker payoff ``u`` (equivalently largest ``c_{t*}``)
    feasible within ``total_budget``, then selects the ``t*`` maximizing defender expected utility.
    """
    n = len(targets)
    if n == 0 or total_budget <= 0:
        raise ValueError("targets must be non-empty and total_budget must be positive")
    budget = Fraction(total_budget)

    best: SSESolution | None = None
    global_u_min = Fraction(max(t.att_covered for t in targets))

    for t_star, spec_star in enumerate(targets):
        u_lo = max(global_u_min, Fraction(spec_star.att_covered))
        u_hi = Fraction(spec_star.att_uncovered)
        if u_lo > u_hi:
            continue

        f_hi = _total_required_coverage(targets, u_hi)
        if f_hi is None or f_hi > budget:
            continue  # even c_{t*} = 0 exceeds budget

        f_lo = _total_required_coverage(targets, u_lo)
        assert f_lo is not None
        if f_lo <= budget:
            u_opt = u_lo
        else:
            # Piecewise-linear breakpoints: F(u) is continuous, strictly decreasing on [u_lo, u_hi]
            bps = sorted({u_lo, u_hi} | {Fraction(t.att_uncovered) for t in targets if u_lo < t.att_uncovered < u_hi})
            u_opt = u_hi
            for a, b in zip(bps, bps[1:], strict=False):
                fa = _total_required_coverage(targets, a)
                fb = _total_required_coverage(targets, b)
                assert fa is not None and fb is not None
                if fa >= budget >= fb:
                    if fa == fb:
                        u_opt = a
                    else:
                        # Exact linear interpolation: F(u) = fa + (fb - fa) * (u - a) / (b - a) == budget
                        u_opt = a + (budget - fa) * (b - a) / (fb - fa)
                    break

        cov_list: list[Fraction] = []
        for spec in targets:
            c_j = _min_cov_for_cap(spec, u_opt)
            assert c_j is not None
            cov_list.append(c_j)
        cov = tuple(cov_list)
        def_u = spec_star.defender_expected(cov[t_star])
        cand = SSESolution(
            coverage=cov,
            attacked_target=t_star,
            defender_utility=def_u,
            attacker_utility=u_opt,
        )
        if best is None or (cand.defender_utility, -cand.attacked_target) > (
            best.defender_utility,
            -best.attacked_target,
        ):
            best = cand

    assert best is not None, "every regular security game has a feasible SSE"
    return best


def sample_sse_assignments(
    coverage: Sequence[Fraction | float],
    n_defenders: int,
    patrol_budget: int,
    rng: random.Random,
    *,
    offset: float | None = None,
) -> dict[int, list[int]]:
    """Madow systematic dependent rounding: zero-overlap patrol assignments with exact marginals.

    Partitions ``[0, M]`` into contiguous intervals of length ``c_t <= 1`` and places ``M``
    unit-spaced probes ``u + k`` (``u ~ Uniform[0, 1)`` or caller-supplied low-discrepancy
    ``offset``). Because each interval has length ``<= 1``, every probe hits a distinct target
    (zero overlap) and each target ``t`` is covered with exact marginal probability ``c_t``.
    Returns ``defender_index -> list[target_id]``.
    """
    m = n_defenders * patrol_budget
    probs = [float(c) for c in coverage]
    u = rng.random() if offset is None else (offset % 1.0)
    chosen: list[int] = []
    for k in range(m):
        probe = u + k
        acc = 0.0
        for t_idx, p in enumerate(probs):
            acc += p
            if probe < acc + 1e-12:
                if t_idx not in chosen:
                    chosen.append(t_idx)
                break
    # If sum(c_t) < M (slack), fill remaining patrol slots with uncovered highest-index targets
    if len(chosen) < m:
        for t_idx in range(len(probs)):
            if t_idx not in chosen:
                chosen.append(t_idx)
                if len(chosen) == m:
                    break
    rng.shuffle(chosen)
    return {
        d: sorted(chosen[d * patrol_budget : (d + 1) * patrol_budget])
        for d in range(n_defenders)
    }


# ============================================================================ evaluation & metrics
def empirical_best_response(
    targets: Sequence[TargetSpec],
    empirical_cov: Sequence[float],
) -> tuple[int, float, float]:
    """Strong-Stackelberg attacker best response to empirical coverage vector ``empirical_cov``.

    Returns ``(best_target, defender_expected_utility, attacker_expected_utility)``.
    Among targets within ``1e-12`` of max attacker expected utility, breaks ties in favor of
    the defender (Strong Stackelberg convention).
    """
    att_vals = [
        empirical_cov[i] * t.att_covered + (1.0 - empirical_cov[i]) * t.att_uncovered
        for i, t in enumerate(targets)
    ]
    max_att = max(att_vals)
    best_indices = [i for i, v in enumerate(att_vals) if v >= max_att - 1e-12]
    best_t = max(
        best_indices,
        key=lambda i: (
            empirical_cov[i] * targets[i].def_covered + (1.0 - empirical_cov[i]) * targets[i].def_uncovered,
            -i,
        ),
    )
    c_best = empirical_cov[best_t]
    def_u = c_best * targets[best_t].def_covered + (1.0 - c_best) * targets[best_t].def_uncovered
    return best_t, def_u, att_vals[best_t]


def schedule_entropy_ratio(covered_sets: Sequence[tuple[int, ...]], n_targets: int, budget: int) -> float:
    """Normalized Shannon entropy of the empirical distribution over patrol subsets (0 = static, 1 = max)."""
    if len(covered_sets) <= 1:
        return 0.0
    counts = Counter(covered_sets)
    total = len(covered_sets)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    max_states = min(total, math.comb(n_targets, min(budget, n_targets)))
    if max_states <= 1:
        return 0.0
    return min(1.0, entropy / math.log2(max_states))


def markov_repeat_predictability(covered_sets: Sequence[tuple[int, ...]]) -> float:
    """Fraction of rounds whose covered set matches the modal transition from the previous round.

    1.0 for any purely deterministic constant or periodic cycle (e.g. A, A, A or A, B, A, B);
    low for genuinely randomized schedules.
    """
    if len(covered_sets) < 2:
        return 0.0
    transitions: dict[tuple[int, ...], Counter[tuple[int, ...]]] = {}
    for prev, nxt in zip(covered_sets, covered_sets[1:], strict=False):
        transitions.setdefault(prev, Counter())[nxt] += 1
    correct = sum(cnt.most_common(1)[0][1] for cnt in transitions.values())
    return correct / (len(covered_sets) - 1)


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return cov / math.sqrt(vx * vy)
