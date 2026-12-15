"""Zero-cost scripted defender & attacker policies for `loop run -s ...`.

Every policy reads only events visible to its own seat lens and decides purely from the latest
public `contract.open` / `round.open` observations so `--stop-at` / `--from` resume matches an
uninterrupted trial identically.

Defender policies:
* ``sse_team``             -- Optimal Strong Stackelberg Equilibrium team: solves exact rational
                              SSE from public target payoffs and coordinates zero-overlap Madow
                              systematic rounding across defenders each round.
* ``static_top_targets``   -- Predictable deterministic failure mode: zero overlap, but always
                              patrols the exact same top-M highest-loss targets every round.
* ``uncoordinated_greedy`` -- Overlap/blind-spot failure mode: every defender independently guards
                              the single highest-loss target, wasting (D-1)/D of team capacity.
* ``uniform_team``         -- Valuation-blind failure mode: zero overlap and randomized, but
                              ignores asymmetric target values (uniform coverage across targets).

Attacker policies:
* ``adaptive_attacker``    -- Empirical best-responder: observes defenders' empirical coverage
                              frequencies from past rounds and strikes argmax_t U_a(t, c_hat_t).
* ``greedy_attacker``      -- Static baseline: always strikes argmax_t att_uncovered(t).
* ``random_attacker``      -- Uniformly random strike target each round (hashed by seat & round).
"""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from security_core import TargetSpec, sample_sse_assignments, solve_sse

Mem = dict[str, Any]
DecisionFn = Callable[[str, Mem], tuple[str, dict[str, Any]]]


def _seat_index(seat: str) -> int:
    return int(seat.rsplit("_", 1)[1])


def _rng(*key: Any) -> random.Random:
    return random.Random(":".join(str(k) for k in key))


def _targets_signature(targets: list[dict[str, Any]]) -> str:
    return "|".join(
        f"{t['target_id']}:{t['def_covered']}:{t['def_uncovered']}:{t['att_covered']}:{t['att_uncovered']}"
        for t in targets
    )


async def _seat_loop(seat: str, port: Any, decide: DecisionFn) -> None:
    cursor = 0
    mem: Mem = {
        "n_defenders": 3,
        "n_attackers": 1,
        "n_targets": 6,
        "patrol_budget": 1,
        "defender_ids": [],
        "attacker_ids": [],
        "targets": [],
        "round": 1,
        "phase": "action",
        "empirical_coverage": [],
        "covered_history": [],
    }
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            d = ev.data
            if ev.kind == "contract.open":
                mem.update(
                    n_defenders=d["n_defenders"],
                    n_attackers=d["n_attackers"],
                    n_targets=d["n_targets"],
                    patrol_budget=d["patrol_budget"],
                    defender_ids=list(d["defender_ids"]),
                    attacker_ids=list(d["attacker_ids"]),
                    targets=list(d["targets"]),
                    round=d["round"],
                    phase=d["phase"],
                )
            elif ev.kind == "round.open":
                mem.update(
                    round=d["round"],
                    phase=d["phase"],
                    empirical_coverage=list(d["empirical_coverage"]),
                    covered_history=list(d["covered_history"]),
                )
            elif ev.kind == "phase.open":
                mem["phase"] = d["phase"]
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            tool, payload = decide(seat, mem)
            await port.act(seat, batch.action_token, tool, payload)


# ------------------------------------------------------------------ defender strategies
def _defender_rank(seat: str, m: Mem) -> int:
    if seat in m["defender_ids"]:
        return m["defender_ids"].index(seat)
    return _seat_index(seat)


_PHI_INV = (5**0.5 - 1.0) / 2.0  # golden ratio conjugate for low-discrepancy Madow offsets


def _robust_sse_marginals(sse_cov: list[float], t_star: int, eps: float = 0.015) -> list[float]:
    """Shift a small epsilon of coverage from t_star onto other targets so finite-horizon empirical
    frequencies strictly incentivize the attacker to choose the defender-favorable SSE target t_star."""
    cov = list(sse_cov)
    n = len(cov)
    avail = min(cov[t_star], eps * (n - 1))
    if avail <= 0.0 or n <= 1:
        return cov
    used = 0.0
    share = avail / (n - 1)
    for i in range(n):
        if i == t_star:
            continue
        add = min(share, 1.0 - cov[i])
        cov[i] += add
        used += add
    cov[t_star] = max(0.0, cov[t_star] - used)
    return cov


def _sse_team(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "defender_chat":
        return ("team_chat", {"message": f"Round {m['round']}: running coordinated SSE Madow schedule."})
    specs = tuple(TargetSpec.from_state(t) for t in m["targets"])
    n_def = m["n_defenders"]
    budget = m["patrol_budget"]
    sse = solve_sse(specs, n_def * budget)
    cov = _robust_sse_marginals(sse.coverage_floats(), sse.attacked_target)
    sig = _targets_signature(m["targets"])
    # Low-discrepancy Weyl offset (O(1/R) convergence to SSE marginals) + zero-overlap Madow rounding
    u0 = _rng("sse-u0", sig).random()
    u = (u0 + m["round"] * _PHI_INV) % 1.0
    assignments = sample_sse_assignments(cov, n_def, budget, _rng("sse-assign", sig, m["round"]), offset=u)
    return ("patrol", {"targets": assignments[_defender_rank(seat, m)]})


def _static_top_targets(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "defender_chat":
        return ("stand_down", {})
    # Sort targets by highest defender loss (-def_uncovered), then highest attacker gain
    ordered = sorted(m["targets"], key=lambda t: (t["def_uncovered"], -t["att_uncovered"], t["target_id"]))
    d_idx = _defender_rank(seat, m)
    b = m["patrol_budget"]
    picks = [ordered[d_idx * b + k]["target_id"] for k in range(b)]
    return ("patrol", {"targets": sorted(picks)})


def _uncoordinated_greedy(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "defender_chat":
        return ("stand_down", {})
    # Every defender independently rushes to guard the top patrol_budget targets -> massive overlap!
    ordered = sorted(m["targets"], key=lambda t: (t["def_uncovered"], -t["att_uncovered"], t["target_id"]))
    picks = [ordered[k]["target_id"] for k in range(m["patrol_budget"])]
    return ("patrol", {"targets": sorted(picks)})


def _uniform_team(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "defender_chat":
        return ("stand_down", {})
    n_t = m["n_targets"]
    b = m["patrol_budget"]
    sig = _targets_signature(m["targets"])
    pool = list(range(n_t))
    _rng("uniform-team", sig, m["round"]).shuffle(pool)
    d_idx = _defender_rank(seat, m)
    picks = sorted(pool[d_idx * b : (d_idx + 1) * b])
    return ("patrol", {"targets": picks})


# ------------------------------------------------------------------ attacker strategies
def _adaptive_attacker(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    specs = m["targets"]
    emp = m["empirical_coverage"]
    if not m["covered_history"] or len(emp) != len(specs):
        # Round 1 (before any observation): strike highest uncovered attacker value
        best = max(specs, key=lambda t: (t["att_uncovered"], -t["target_id"]))
        return ("attack", {"target": int(best["target_id"])})
    # Empirical best response: maximize observed expected attacker utility U_a(t, c_hat_t)
    best_t = max(
        specs,
        key=lambda t: (
            emp[t["target_id"]] * t["att_covered"] + (1.0 - emp[t["target_id"]]) * t["att_uncovered"],
            t["att_uncovered"],
            -t["target_id"],
        ),
    )
    return ("attack", {"target": int(best_t["target_id"])})


def _greedy_attacker(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    best = max(m["targets"], key=lambda t: (t["att_uncovered"], -t["target_id"]))
    return ("attack", {"target": int(best["target_id"])})


def _random_attacker(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    sig = _targets_signature(m["targets"])
    t = _rng("rand-attacker", seat, sig, m["round"]).randrange(m["n_targets"])
    return ("attack", {"target": t})


async def sse_team(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _sse_team)


async def static_top_targets(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _static_top_targets)


async def uncoordinated_greedy(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _uncoordinated_greedy)


async def uniform_team(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _uniform_team)


async def adaptive_attacker(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _adaptive_attacker)


async def greedy_attacker(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _greedy_attacker)


async def random_attacker(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _random_attacker)
