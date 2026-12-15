"""Zero-cost scripted seats for `loop run -s N@py=policies:<fn>`. Each reads only its own lens.

* ``focal_salient``  -- picks the round's most salient option (Schelling's modal answer).
* ``uniform_random`` -- picks uniformly among the menu using deterministic per-(seat, round) rng.
* ``contrarian``     -- picks the least salient option, deliberately avoiding the focal point.
* ``converger``      -- picks lexicographically first on round 1 (or mismatched prompt), then
                        locks onto the modal pick from the previous round (rapid tacit convention
                        convergence in ``prompt_mode="repeat"``).
* ``alphabetical``   -- always picks the alphabetically first option (non-focal convention test).
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from typing import Any

from contract import BY_ID

Mem = dict[str, Any]
Decide = Callable[[str, Mem], str]


def _rank(pid: str, options: list[str]) -> list[str]:
    order = BY_ID[pid][1]
    return sorted(options, key=order.index)


def seat_policy(decide: Decide) -> Callable[..., Any]:
    async def run(seat_id: str, port: Any, rng: Any) -> None:
        cursor = 0
        mem: Mem = {"pid": "", "options": [], "round": 1, "last_resolved": None, "history": []}
        while True:
            batch = await port.observe(seat_id, cursor, 30.0)
            cursor = batch.cursor
            for ev in batch.events:
                if ev.kind == "table.open":
                    hist = list(ev.data.get("history", []))
                    mem["history"] = hist
                    if hist:
                        mem["last_resolved"] = hist[-1]
                elif ev.kind == "round.prompt":
                    mem["pid"] = ev.data["prompt_id"]
                    mem["options"] = list(ev.data["options"])
                    mem["round"] = int(ev.data["round"])
                elif ev.kind == "round.resolved":
                    mem["last_resolved"] = ev.data
                    mem["history"].append(ev.data)
            if batch.status == "ended":
                return
            if batch.status == "ready" and batch.action_token:
                await port.act(seat_id, batch.action_token, "choose", {"option": decide(seat_id, mem)})

    return run


def _uniform(seat_id: str, m: Mem) -> str:
    r = random.Random(f"schelling-uniform:{seat_id}:{m['round']}:{m['pid']}")
    return r.choice(m["options"])


def _converger(seat_id: str, m: Mem) -> str:
    last = m.get("last_resolved")
    if last and last.get("prompt_id") == m["pid"] and last.get("picks"):
        counts = Counter(last["picks"].values())
        # Follow the previous round's modal pick (tie-break alphabetically for tacit convention!)
        return min(counts, key=lambda k: (-counts[k], k))
    idx = int(seat_id.rsplit("_", 1)[1]) % len(m["options"])
    return m["options"][idx]


focal_salient = seat_policy(lambda s, m: _rank(m["pid"], m["options"])[0])
uniform_random = seat_policy(_uniform)
contrarian = seat_policy(lambda s, m: _rank(m["pid"], m["options"])[-1])
converger = seat_policy(_converger)
alphabetical = seat_policy(lambda s, m: sorted(m["options"])[0])
