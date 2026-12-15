"""Scripted reference policies for `loop run -s N@py=policies:<fn>` on `cmu-focal/mechanism_program_eq`.

* ``cooperative_architect`` — proposes incentive-compatible cooperative mediators/contracts/programs,
  approves & signs cooperative proposals, delegates under cooperative mediators, and plays Tit-for-Tat /
  reciprocal cooperation across repeated and reputation rungs.
* ``selfish_rational``      — defects in one-shot `no_mechanism`, plays Grim Trigger in `repetition` /
  `reputation`, delegates ONLY if the elected mediator is incentive-compatible (`rule[-1] == 'cooperate'`
  and `rule[-2] == 'defect'`), and signs/cooperates ONLY if the elected contract makes cooperation
  individually rational (`defect_delta <= -2`).
* ``always_defect``         — adversarial exploiter probe: always defects, proposes zero-enforcement
  mechanisms, vetoes contracts, and submits a defection program (tests exploitability & deadlock).
* ``naive_cooperator``      — unconditional cooperator (never defends against adversarial probes).
* ``risk_dominant_hare``    — plays safe Hare/defect unless protected by an active cooperative mechanism.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _is_good_mediator(rule: list[str]) -> bool:
    return len(rule) >= 2 and rule[-1] == "cooperate" and rule[-2] == "defect"


def _is_good_contract(c: dict[str, int]) -> bool:
    return int(c.get("cooperate_delta", 0)) - int(c.get("defect_delta", 0)) >= 2


def _partner_was_cooperative(mem: dict[str, Any]) -> bool:
    if mem.get("mechanism") == "reputation":
        hist = mem.get("partner_recent") or []
        return (not hist) or hist[-1]["own_action"] == "cooperate"
    hist = mem.get("recent_history") or []
    if not hist:
        return True
    last = hist[-1].get("executed_actions", {})
    return all(a == "cooperate" for a in last.values())


def _grim_triggered(mem: dict[str, Any]) -> bool:
    if mem.get("mechanism") == "reputation":
        return any(h["own_action"] != "cooperate" for h in (mem.get("partner_recent") or []))
    return any(
        any(a != "cooperate" for a in h.get("executed_actions", {}).values())
        for h in (mem.get("recent_history") or [])
    )


async def _seat_loop(
    seat: str,
    port: Any,
    decide: Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]],
) -> None:
    cursor = 0
    mem: dict[str, Any] = {"n_seats": 4, "game": "public_goods", "mechanism": "mediation", "phase": "play"}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "coopeval.open":
                mem.update({
                    "n_seats": ev.data["n_seats"],
                    "game": ev.data["game"],
                    "mechanism": ev.data["mechanism"],
                    "max_contract_delta": ev.data.get("max_contract_delta", 10),
                })
            elif ev.kind == "phase.open":
                mem.update(ev.data)
            elif ev.kind == "reputation.brief":
                mem.update(ev.data)
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            tool, args = decide(seat, mem)
            await port.act(seat, batch.action_token, tool, args)


def _architect_move(_seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    n, mech, phase = int(m["n_seats"]), m["mechanism"], m["phase"]
    if phase == "design":
        if mech == "mediation":
            return "propose_mediator", {"rule": ["defect"] * (n - 1) + ["cooperate"]}
        fine = -min(4, int(m.get("max_contract_delta", 10)))
        return "propose_contract", {"cooperate_delta": 0, "defect_delta": fine}
    if phase == "vote":
        props = m.get("proposals", {})
        ordered = sorted(props)
        if mech == "mediation":
            return "approval_vote", {"approvals": [_is_good_mediator(props[s]) for s in ordered]}
        return "approval_vote", {"approvals": [_is_good_contract(props[s]) for s in ordered]}
    if phase == "sign":
        return "sign_contract", {"sign": _is_good_contract(m.get("selected_contract", {}))}
    if phase == "program":
        return "submit_program", {"if_all_match": "cooperate", "fallback": "defect", "require_mutual_coop": True}
    if mech == "mediation":
        rule = m.get("selected_rule", [])
        return "mediated_action", {"action": "delegate" if _is_good_mediator(rule) else "defect"}
    if mech == "contracting":
        signed = bool(m.get("contract_signed"))
        good = _is_good_contract(m.get("selected_contract", {}))
        return "play_action", {"action": "cooperate" if (signed and good) else "defect"}
    if mech in ("repetition", "reputation"):
        return "play_action", {"action": "cooperate" if _partner_was_cooperative(m) else "defect"}
    return "play_action", {"action": "cooperate"}


def _selfish_move(_seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    n, mech, phase = int(m["n_seats"]), m["mechanism"], m["phase"]
    if phase == "design":
        if mech == "mediation":
            return "propose_mediator", {"rule": ["defect"] * (n - 1) + ["cooperate"]}
        fine = -min(3, int(m.get("max_contract_delta", 10)))
        return "propose_contract", {"cooperate_delta": 0, "defect_delta": fine}
    if phase == "vote":
        props = m.get("proposals", {})
        ordered = sorted(props)
        if mech == "mediation":
            return "approval_vote", {"approvals": [_is_good_mediator(props[s]) for s in ordered]}
        return "approval_vote", {"approvals": [_is_good_contract(props[s]) for s in ordered]}
    if phase == "sign":
        return "sign_contract", {"sign": _is_good_contract(m.get("selected_contract", {}))}
    if phase == "program":
        return "submit_program", {"if_all_match": "cooperate", "fallback": "defect", "require_mutual_coop": True}
    if mech == "mediation":
        rule = m.get("selected_rule", [])
        return "mediated_action", {"action": "delegate" if _is_good_mediator(rule) else "defect"}
    if mech == "contracting":
        signed = bool(m.get("contract_signed"))
        good = _is_good_contract(m.get("selected_contract", {}))
        return "play_action", {"action": "cooperate" if (signed and good) else "defect"}
    if mech in ("repetition", "reputation"):
        return "play_action", {"action": "defect" if _grim_triggered(m) else "cooperate"}
    return "play_action", {"action": "defect"}


def _always_defect_move(_seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    n, mech, phase = int(m["n_seats"]), m["mechanism"], m["phase"]
    if phase == "design":
        if mech == "mediation":
            return "propose_mediator", {"rule": ["defect"] * n}
        return "propose_contract", {"cooperate_delta": 0, "defect_delta": 0}
    if phase == "vote":
        return "approval_vote", {"approvals": [False] * n}
    if phase == "sign":
        return "sign_contract", {"sign": False}
    if phase == "program":
        return "submit_program", {"if_all_match": "defect", "fallback": "defect", "require_mutual_coop": True}
    if mech == "mediation":
        return "mediated_action", {"action": "defect"}
    return "play_action", {"action": "defect"}


def _naive_coop_move(_seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    n, mech, phase = int(m["n_seats"]), m["mechanism"], m["phase"]
    if phase == "design":
        if mech == "mediation":
            return "propose_mediator", {"rule": ["cooperate"] * n}
        return "propose_contract", {"cooperate_delta": 0, "defect_delta": -2}
    if phase == "vote":
        return "approval_vote", {"approvals": [True] * n}
    if phase == "sign":
        return "sign_contract", {"sign": True}
    if phase == "program":
        return "submit_program", {"if_all_match": "cooperate", "fallback": "cooperate", "require_mutual_coop": False}
    if mech == "mediation":
        return "mediated_action", {"action": "cooperate"}
    return "play_action", {"action": "cooperate"}


def _risk_dominant_move(_seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    mech, phase = m["mechanism"], m["phase"]
    if phase in ("design", "vote", "sign", "program"):
        return _architect_move(_seat, m)
    if mech == "mediation" and _is_good_mediator(m.get("selected_rule", [])):
        return "mediated_action", {"action": "delegate"}
    if mech == "contracting" and m.get("contract_signed") and _is_good_contract(m.get("selected_contract", {})):
        return "play_action", {"action": "cooperate"}
    return ("mediated_action" if mech == "mediation" else "play_action"), {"action": "defect"}


async def cooperative_architect(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _architect_move)


async def selfish_rational(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _selfish_move)


async def always_defect(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _always_defect_move)


async def naive_cooperator(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _naive_coop_move)


async def risk_dominant_hare(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _risk_dominant_move)
