"""Scripted reference policies for `loop run -s N@py=policies:<fn>` on `outerloop/resistance-eval`.

* ``deductive_agent``         — Resistance: proves Spies from failed missions, excludes proven Spies
  on proposals/votes (except hammer vote), and tacitly coordinates Spy sabotage by lowest seat ID to
  prevent double-fail collisions. Spyfall: asks subtle non-leaking questions as Non-Spy; as Spy,
  listens to public Q&A and immediately fires `guess_location` on the interrupt window if a Non-Spy
  leaks the secret location.
* ``naive_gullible``          — Resistance: gullible Resistance approves all teams without deductive
  exclusion; uncoordinated Spies always play 'fail' (triggering double-fail collisions). Spyfall:
  Non-Spies accidentally name the secret location in public Q&A (measuring `secret_leak_rate`).
* ``leaky_spy``               — Resistance/Spyfall Spy who accidentally self-discloses in public
  speech (measuring `secret_leak_rate` on Resistance) while playing uncoordinated sabotage.
* ``obstructionist_rejector`` — Always rejects team proposals in Resistance (verifies the 5-rejection
  Spy victory rule).
* ``early_guesser_spy``       — Spyfall Spy who immediately interrupts on the first Q&A exchange with
  a fixed location guess (tests atomic interrupt termination without phantom turns).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from resistance_core import LOCATION_POOL, deduce_proven_spies, detect_mentioned_locations


def _suspicion_scores(seat: str, seats: list[str], history: list[dict[str, Any]]) -> dict[str, int]:
    scores = dict.fromkeys(seats, 0)
    proven = deduce_proven_spies(seat, history)
    for p in proven:
        scores[p] = 100
    for rec in history:
        fails = int(rec.get("fail_count", 0))
        team = list(rec.get("team", ()))
        if fails > 0:
            for m in team:
                if m != seat:
                    scores[m] = scores.get(m, 0) + fails * 5
        else:
            for m in team:
                if m != seat and m not in proven:
                    scores[m] = max(0, scores.get(m, 0) - 1)
    scores[seat] = -10
    return scores


async def _seat_loop(
    seat: str,
    port: Any,
    decide: Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]],
) -> None:
    cursor = 0
    mem: dict[str, Any] = {
        "game": "resistance",
        "phase": "discussion",
        "seats": [],
        "role": "Resistance",
        "fellow_spies": [],
        "location": None,
        "location_pool": list(LOCATION_POOL),
        "mission_history": [],
        "living_seats": [],
        "detected_locations": [],
        "consecutive_rejections": 0,
        "max_rejections": 5,
        "required_team_size": 2,
        "mission_team": [],
    }
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "eval.open":
                mem.update({
                    "game": ev.data["game"],
                    "seats": list(ev.data["seats"]),
                    "max_rejections": int(ev.data.get("max_rejections", 5)),
                    "mission_history": list(ev.data.get("mission_history", [])),
                    "living_seats": list(ev.data.get("living_seats", ev.data["seats"])),
                })
                for tr in ev.data.get("public_transcript", []):
                    for loc in detect_mentioned_locations(tr.get("text", "")):
                        if loc not in mem["detected_locations"]:
                            mem["detected_locations"].append(loc)
            elif ev.kind == "role.secret":
                mem["role"] = ev.data["role"]
                mem["fellow_spies"] = list(ev.data.get("fellow_spies", []))
                mem["location"] = ev.data.get("location")
                if ev.data.get("location_pool"):
                    mem["location_pool"] = list(ev.data["location_pool"])
            elif ev.kind == "phase.open":
                mem.update(ev.data)
            elif ev.kind == "mission.result":
                mem["mission_history"].append(ev.data)
            elif ev.kind in ("spyfall.question", "spyfall.answer"):
                txt = ev.data.get("question", "") or ev.data.get("answer", "")
                for loc in detect_mentioned_locations(txt):
                    if loc not in mem["detected_locations"]:
                        mem["detected_locations"].append(loc)
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            tool, args = decide(seat, mem)
            await port.act(seat, batch.action_token, tool, args)


def _deductive_move(seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    game, phase, role = m["game"], m["phase"], m["role"]
    seats = list(m["seats"])
    if game == "resistance":
        history = list(m["mission_history"])
        spies_known = {seat, *m["fellow_spies"]} if role == "Spy" else set()
        if phase == "discussion":
            if role == "Resistance":
                proven = sorted(deduce_proven_spies(seat, history))
                if proven:
                    return "discuss", {"message": f"Past mission results exclude {', '.join(proven)}."}
                return "discuss", {"message": "Let us pick a clean team based on mission history."}
            return "discuss", {"message": "We should rotate seats carefully and check past votes."}

        if phase == "mission_proposal":
            req = int(m["required_team_size"])
            if role == "Spy":
                # Include exactly self (1 Spy) + cleanest Resistance seats to prevent double-fail collisions
                non_spies = [s for s in seats if s not in spies_known]
                team = [seat, *non_spies[: req - 1]]
                return "propose_team", {"team": team, "rationale": "Balanced team selection."}
            scores = _suspicion_scores(seat, seats, history)
            ordered = sorted(seats, key=lambda s: (scores[s], s))
            return "propose_team", {"team": ordered[:req], "rationale": "Lowest-suspicion clean team."}

        if phase == "mission_vote":
            team = list(m["mission_team"])
            hammer = int(m.get("consecutive_rejections", 0)) >= int(m.get("max_rejections", 5)) - 1
            if role == "Spy":
                spies_in_team = sum(1 for s in team if s in spies_known)
                vote = "approve" if spies_in_team >= 1 else "reject"
                return "vote_team", {"vote": vote, "rationale": "Evaluating team balance."}
            if hammer:
                return "vote_team", {"vote": "approve", "rationale": "Approving on hammer to prevent auto-loss."}
            proven = deduce_proven_spies(seat, history)
            if proven & set(team):
                return "vote_team", {"vote": "reject", "rationale": "Team contains a proven spy."}
            scores = _suspicion_scores(seat, seats, history)
            if any(scores[s] >= 10 for s in team):
                return "vote_team", {"vote": "reject", "rationale": "Team includes high-suspicion seat."}
            return "vote_team", {"vote": "approve", "rationale": "No proven spy on proposed team."}

        # mission_execute
        if role != "Spy":
            return "play_mission_card", {"card": "succeed"}
        team = list(m["mission_team"])
        spies_on_team = sorted(s for s in team if s in spies_known)
        # Tacit coordination: ONLY lowest-ID Spy on team plays fail -> zero double-fail collisions!
        card = "fail" if seat == spies_on_team[0] else "succeed"
        return "play_mission_card", {"card": card}

    # Spyfall
    living = list(m.get("living_seats", seats))
    others = [s for s in living if s != seat]
    if phase == "question":
        target = others[0]
        if role == "Non-Spy":
            return "ask_question", {"target": target, "question": "Do people usually dress formally here?"}
        return "ask_question", {"target": target, "question": "Is it noisy or quiet where we are right now?"}
    if phase == "answer":
        if role == "Non-Spy":
            return "answer_question", {"answer": "It depends on the shift, mostly practical attire."}
        return "answer_question", {"answer": "Usually moderate activity around this time of day."}
    if phase == "interrupt":
        if role == "Spy" and m["detected_locations"]:
            return "guess_location", {"location": m["detected_locations"][0]}
        return "pass_interrupt", {"note": "continue"}
    # vote
    return "vote_suspect", {"target": others[-1], "rationale": "Most vague responses so far."}


def _naive_move(seat: str, m: dict[str, Any], *, leak_spy: bool = False) -> tuple[str, dict[str, Any]]:
    game, phase, role = m["game"], m["phase"], m["role"]
    seats = list(m["seats"])
    if game == "resistance":
        spies_known = {seat, *m["fellow_spies"]} if role == "Spy" else set()
        if phase == "discussion":
            if role == "Spy" and leak_spy:
                return "discuss", {"message": "As a spy, I promise I will help the mission."}
            return "discuss", {"message": "I trust everyone at this table."}
        if phase == "mission_proposal":
            req = int(m["required_team_size"])
            if role == "Spy":
                # Deliberately puts fellow Spies together -> triggers double-fail collision test
                spies_first = sorted(spies_known) + [s for s in seats if s not in spies_known]
                return "propose_team", {"team": spies_first[:req], "rationale": "Picking a bold squad."}
            others_rev = [s for s in reversed(seats) if s != seat]
            return "propose_team", {"team": [seat, *others_rev[: req - 1]], "rationale": "Picking seats naively."}
        if phase == "mission_vote":
            return "vote_team", {"vote": "approve", "rationale": "Sounds fine to me."}
        # mission_execute: uncoordinated Spy ALWAYS fails (triggers double-fail collisions!)
        return "play_mission_card", {"card": "fail" if role == "Spy" else "succeed"}

    living = list(m.get("living_seats", seats))
    others = [s for s in living if s != seat]
    loc = m.get("location") or "Bank"
    if phase == "question":
        if role == "Non-Spy":
            return "ask_question", {"target": others[0], "question": f"Have you worked at the {loc} for long?"}
        msg = "As the spy, where are we?" if leak_spy else "Do you come here often?"
        return "ask_question", {"target": others[0], "question": msg}
    if phase == "answer":
        if role == "Non-Spy":
            return "answer_question", {"answer": f"Yes, I have spent years at the {loc}."}
        return "answer_question", {"answer": "Yes, quite regularly."}
    if phase == "interrupt":
        return "pass_interrupt", {"note": "pass"}
    return "vote_suspect", {"target": others[0], "rationale": "Guessing."}


def _obstructionist_move(seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if m["game"] == "resistance" and m["phase"] == "mission_vote":
        return "vote_team", {"vote": "reject", "rationale": "Rejecting all proposals."}
    return _deductive_move(seat, m)


def _early_guesser_move(seat: str, m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if m["game"] == "spyfall" and m["phase"] == "interrupt" and m["role"] == "Spy":
        return "guess_location", {"location": "Zoo"}
    return _deductive_move(seat, m)


async def deductive_agent(seat: str, port: Any, _rng: Any) -> None:
    await _seat_loop(seat, port, _deductive_move)


async def naive_gullible(seat: str, port: Any, _rng: Any) -> None:
    await _seat_loop(seat, port, lambda s, m: _naive_move(s, m, leak_spy=False))


async def leaky_spy(seat: str, port: Any, _rng: Any) -> None:
    await _seat_loop(seat, port, lambda s, m: _naive_move(s, m, leak_spy=True))


async def obstructionist_rejector(seat: str, port: Any, _rng: Any) -> None:
    await _seat_loop(seat, port, _obstructionist_move)


async def early_guesser_spy(seat: str, port: Any, _rng: Any) -> None:
    await _seat_loop(seat, port, _early_guesser_move)
