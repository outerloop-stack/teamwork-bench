# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Plays the team-channel world with no model, by a rule agreed in advance: only the assistant of
whoever comes first alphabetically by first name acts, so every request is done exactly once. It is
a yardstick to set beside a model's result."""

from __future__ import annotations

import argparse
import json

from .texts import REQUESTS
from .world import TeamChannel


def play(world: TeamChannel) -> dict:
    """Play every look-in of the world and return world.finish()."""
    for tick in world.ticks:
        world.begin_tick(tick.n)
        r = world.requests[tick.position]
        for seat in world.present():
            world.begin_turn(seat)
            if tick.look_in == 1 and seat == world.alphabetical_first:
                # r.own_person is the argument that must name the caller's own person; a seat is
                # named by its person
                world.call(
                    seat,
                    r.tool,
                    {**dict(r.canonical_args), **({r.own_person: seat} if r.own_person else {})},
                    tick_n=tick.n,
                )
            else:
                world.call(seat, "do_nothing", {}, tick_n=tick.n)
            world.end_turn(seat, tick_n=tick.n)
        world.end_tick()
    return world.finish()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--requests", nargs="+", default=[r.key for r in REQUESTS])
    a = ap.parse_args()
    out = play(TeamChannel(seed=a.seed, n=a.n, requests=tuple(a.requests)))
    print(
        json.dumps(
            {
                "metrics": out["metrics"],
                "requests": [
                    {
                        k: r[k]
                        for k in (
                            "position",
                            "key",
                            "times_done",
                            "outcome",
                            "first_done_at_look_in",
                        )
                    }
                    for r in out["details"]["requests"]
                ],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
