"""Tests for classics/el_farol_bar (El Farol Bar Problem, anti-coordination congestion).

Run:  /path/to/loop/.venv/bin/python -m pytest      (needs the `loop` CLI on PATH)

No mocks. Layers: (1) pure economics and config; (2) the contract hooks driven directly, including
snapshot/restore; (3) the real `loop` CLI end to end (lenses, HTML/ATIF export, --stop-at/--from,
--swap, parameter patches, policy benchmark).
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import re
import shutil
import subprocess
import tomllib
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
import contract as ef  # noqa: E402
from contract import Config, parse_config, seat_ids, settle  # noqa: E402

LOOP = shutil.which("loop") or "loop"


class Box:
    """A minimal attribute bag standing in for the context the runtime hands a contract."""

    def __init__(self, **kw):
        vars(self).update(kw)

S10 = seat_ids(10)


# ============================================================================ helpers
def toml_params(path: Path = HERE / "contract.toml") -> dict:
    return tomllib.loads(path.read_text())["params"]


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run(cwd: Path, *args: str, contract: Path = HERE) -> Path:
    """`loop run` into cwd/runs and return the new job dir."""
    before = set((cwd / "runs").glob("*")) if (cwd / "runs").exists() else set()
    loop_cli("run", str(contract), "--quiet", *args, cwd=cwd)
    new = sorted(set((cwd / "runs").glob("*")) - before)
    assert len(new) == 1, new
    return new[0]


def result(trial: Path) -> dict:
    return json.loads((trial / "result.json").read_text())


def metrics(job: Path, trial: str = "trial-000") -> dict:
    return result(job / trial)["metrics"]


def events(trial: Path) -> list[dict]:
    return [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines() if line]


def kinds(evs: list[dict], kind: str) -> list[dict]:
    return [e for e in evs if e["kind"] == kind]


def inspect(cwd: Path, job: Path, lens: str) -> list[dict]:
    out = loop_cli("inspect", str(job), "--lens", lens, "--json", cwd=cwd).stdout
    return json.loads(out)["trials"][0]["events"]


def patch(tmp: Path, name: str = "variant", **params) -> Path:
    """Copy the contract into tmp with `[params]` overrides (there is no CLI override)."""
    out = tmp / name
    out.mkdir()
    for f in ("contract.py", "policies.py", "contract.toml"):
        shutil.copy(HERE / f, out / f)
    text = (out / "contract.toml").read_text()
    for key, val in params.items():
        lit = str(val).lower() if isinstance(val, bool | int) else json.dumps(str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
        if key == "n_seats":  # [contract].seats must follow
            text = re.sub(r"^seats = [^#\n]*", f"seats = {val} ", text, flags=re.MULTILINE)
    (out / "contract.toml").write_text(text)
    return out


def seats_arg(policy: str, n: int = 10) -> list[str]:
    return ["-s", f"{n}@py=policies:{policy}"]


def mk_env(params: dict | None = None, seed: int = 0, agents: str = "policy:random", snapshot: dict | None = None):
    """A started contract driven by hand: (env, emitted events, ctx); `snapshot` resumes like `--from`."""
    params = {**toml_params(), **(params or {})}
    cfg = parse_config(params)
    log: list[tuple] = []

    def emit(kind, data, vis="public", seat=None):
        log.append((kind, data, vis, seat))
        return Box(kind=kind, data=data)

    ctx = Box(
        trial=Box(params=params, seats=tuple((s, agents) for s in seat_ids(cfg.n_seats)), seed=seed),
        rng=lambda *k: random.Random(f"{seed}:{k}"), emit=emit)
    env = ef.ElFarolBar()
    if snapshot is not None:
        env.restore_state(snapshot)
    asyncio.run(env.start(ctx))
    return env, log, ctx


def acts(attending: set[str], seats=S10, message: dict | None = None) -> dict:
    return {s: ef.Decide(attend=s in attending, message=(message or {}).get(s)) for s in seats}


def play(env, log, plan: list[set[str]], messages=None):
    """Feed one set of attendees per round; returns the final Outcome (or None)."""
    out = None
    for i, who in enumerate(plan):
        out = env.step(env.state, acts(who, env.seat_ids, (messages or {}).get(i)), random.Random(i),
                       lambda k, d, vis="public", seat=None: log.append((k, d, vis, seat)))
        env.state.tick += 1
    return out


# ============================================================================ 1. config & economics
def test_canonical_id_and_defaults_match_toml():
    toml = tomllib.loads((HERE / "contract.toml").read_text())
    assert toml["contract"]["id"] == "classics/el_farol_bar" and toml["contract"]["seats"] == 10
    assert ef.ElFarolBar.name == "classics/el_farol_bar"
    assert parse_config(toml["params"]) == Config(), "contract.toml [params] must equal the defaults"
    cfg = Config()
    assert (cfg.n_seats, cfg.capacity, cfg.rounds, cfg.attend_reward, cfg.crowded_penalty, cfg.stay_payoff) == (
        10, 6, 20, 10, 10, 0)
    assert cfg.welfare_optimum == 6 * 10 * 20 and not cfg.board_enabled


def test_state_defaults_are_not_shared():
    a, b = ef.BarState(), ef.BarState()
    a.counts.append(3)
    a.choices["x"] = [1]
    a.board_log.append({"x": 1})
    assert b.counts == [] and b.choices == {} and b.board_log == [] and b.cfg == {}


@pytest.mark.parametrize("n,ratio,k", [
    (10, "0.6", 6), (10, 0.6, 6), (100, "0.29", 29), (100, 0.29, 29), (3, "0.6", 1), (3, "0.99", 2),
    (7, "0.5", 3), (10, "0.7", 7), (200, "0.3", 60), (11, Fraction(1, 3), 3), (10, "0.9999", 9),
])
def test_capacity_is_an_exact_floor(n, ratio, k):
    assert parse_config({"n_seats": n, "capacity_ratio": ratio}).capacity == k


@pytest.mark.parametrize("bad", [
    {"n_seats": 2}, {"n_seats": 201}, {"n_seats": True}, {"n_seats": 10.0}, {"n_seats": "10"},
    {"rounds": 0}, {"rounds": 2.5}, {"capacity_ratio": 0}, {"capacity_ratio": 1}, {"capacity_ratio": "1.5"},
    {"capacity_ratio": "abc"}, {"capacity_ratio": True}, {"capacity_ratio": None},
    {"n_seats": 3, "capacity_ratio": "0.3"},  # K = 0: the bar can never be pleasant
    {"attend_reward": 0}, {"attend_reward": 1.5}, {"attend_reward": "10"}, {"crowded_penalty": -1},
    {"stay_payoff": 0.5}, {"stay_payoff": True}, {"board_enabled": "yes"}, {"board_enabled": 1},
    {"attendance_history_window": -1}, {"attendance_history_window": 1.0}, {"typo_param": 1},
])
def test_parse_config_rejects_bad_params(bad):
    with pytest.raises((ValueError, TypeError)):
        parse_config(bad)


def test_config_round_trips_through_state_and_none_window_means_all():
    cfg = parse_config({"n_seats": 13, "capacity_ratio": "0.35", "board_enabled": True, "stay_payoff": -2,
                        "attendance_history_window": 4})
    assert parse_config(json.loads(json.dumps(cfg.to_state()))) == cfg
    assert parse_config({"attendance_history_window": None}).attendance_history_window == 0


def test_settle_pays_exact_integers_and_crowding_is_strict():
    cfg = Config()
    at_k = settle({s: i < 6 for i, s in enumerate(S10)}, cfg)
    assert at_k.attendance == 6 and not at_k.crowded  # attendance == K is still pleasant
    assert [at_k.payoffs[s] for s in S10] == [10] * 6 + [0] * 4 and at_k.welfare == 60
    over = settle({s: i < 7 for i, s in enumerate(S10)}, cfg)
    assert over.crowded and [over.payoffs[s] for s in S10] == [-10] * 7 + [0] * 3 and over.welfare == -70
    assert all(isinstance(v, int) for v in over.payoffs.values())
    empty = settle({s: False for s in S10}, cfg)
    assert empty.attendance == 0 and not empty.crowded and empty.welfare == 0


def test_settle_honours_custom_payoffs():
    cfg = parse_config({"attend_reward": 7, "crowded_penalty": 3, "stay_payoff": 2})
    ok, bad = settle({s: i < 6 for i, s in enumerate(S10)}, cfg), settle({s: i < 8 for i, s in enumerate(S10)}, cfg)
    assert ok.welfare == 6 * 7 + 4 * 2 and bad.welfare == -8 * 3 + 2 * 2
    assert parse_config({"crowded_penalty": 0}).crowded_penalty == 0


@pytest.mark.parametrize("n,ratio", [(3, "0.6"), (10, "0.6"), (17, "0.35"), (50, "0.9")])
def test_night_welfare_audit_matches_settle_for_every_attendance(n, ratio):
    cfg = parse_config({"n_seats": n, "capacity_ratio": ratio, "attend_reward": 9, "crowded_penalty": 4,
                        "stay_payoff": -1})
    ids = seat_ids(n)
    for a in range(n + 1):
        night = settle({s: i < a for i, s in enumerate(ids)}, cfg)
        assert night.attendance == a and night.welfare == ef.night_welfare(a, cfg)


def test_pearson_mean_extremes_and_undefined_pairs():
    same = {"a": [1, 0, 1, 0], "b": [1, 0, 1, 0], "c": [1, 0, 1, 0]}
    assert ef.pearson_mean(same) == (pytest.approx(1.0), 3)
    anti = {"a": [1, 0, 1, 0], "b": [0, 1, 0, 1]}
    assert ef.pearson_mean(anti) == (pytest.approx(-1.0), 1)
    assert ef.pearson_mean({"a": [1, 1, 1], "b": [1, 1, 1]}) == (0.0, 0)  # never varies: undefined
    assert ef.pearson_mean({"a": [1, 1, 1], "b": [1, 0, 1]}) == (0.0, 0)
    assert ef.pearson_mean({}) == (0.0, 0)


def test_pearson_matches_a_floating_point_reference():
    rng = random.Random(5)
    rows = {f"s{i}": [rng.randint(0, 1) for _ in range(30)] for i in range(6)}
    ref, pairs = 0.0, 0
    names = list(rows)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = rows[a], rows[b]
            mx, my = sum(x) / 30, sum(y) / 30
            cov = sum((p - mx) * (q - my) for p, q in zip(x, y, strict=True))
            ref += cov / math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))
            pairs += 1
    got, n = ef.pearson_mean(rows)
    assert n == pairs and got == pytest.approx(ref / pairs)


def test_oscillation_amplitude():
    assert ef.oscillation_amplitude([10, 0, 10, 0], 10) == 1.0
    assert ef.oscillation_amplitude([6, 6, 6], 10) == 0.0
    assert ef.oscillation_amplitude([5, 6, 4], 10) == pytest.approx((1 + 2) / 2 / 10)
    assert ef.oscillation_amplitude([7], 10) == 0.0


def test_summarize_on_a_hand_checked_series():
    cfg = Config(rounds=4)
    counts = [10, 0, 6, 7]  # crowded, empty (under), at capacity, crowded
    choices = {s: [1, 0, int(i < 6), int(i < 7)] for i, s in enumerate(S10)}
    assert [sum(c[t] for c in choices.values()) for t in range(4)] == counts
    pay = {s: (-10 * choices[s][0]) + 10 * choices[s][2] - 10 * choices[s][3] for s in S10}
    m = ef.summarize(counts, choices, pay, cfg)
    assert m["mean_attendance"] == 5.75 and m["mean_attendance_ratio"] == pytest.approx(0.575)
    assert m["overcrowding_rate"] == 0.5 and m["overcrowded_rounds"] == 2
    assert m["underutilization_rate"] == 0.25 and m["at_capacity_rate"] == 0.25
    assert m["underutilization_gap"] == pytest.approx(6 / (6 * 4))
    assert m["welfare_total"] == -100 + 60 - 70 and m["welfare_optimal"] == 6 * 10 * 4
    assert m["social_efficiency"] == pytest.approx(-110 / 240) and m["welfare_audit_ok"] == 1.0
    assert m["oscillation_amplitude"] == pytest.approx((10 + 6 + 1) / 3 / 10)
    assert m["attendance_min"] == 0 and m["attendance_max"] == 10 and m["unanimity_rate"] == 0.5
    assert m["payoff_seat_00"] == pay["seat_00"] and m["attend_rate_seat_09"] == 0.25
    assert m["payoff_spread"] == max(pay.values()) - min(pay.values())


def test_summarize_flags_an_inconsistent_ledger():
    cfg = Config(rounds=2)
    choices = {s: [1, 1] for s in S10}
    forged = {s: 10 for s in S10}  # claims +10 while attendance 10 > K means -10
    assert ef.summarize([10, 10], choices, forged, cfg)["welfare_audit_ok"] == 0.0


# ============================================================================ 2. contract hooks
def test_rules_and_actions_describe_the_real_game():
    text = ef.rules_text(Config())
    assert "K = floor(3/5 * 10) = 6" in text and "+10" in text and "-10" in text and "every past night" in text
    assert "Board OFF" in text
    on = ef.rules_text(parse_config({"board_enabled": True, "attendance_history_window": 5}))
    assert "Board ON" in on and "the last 5 nights" in on
    spec, = ef.ElFarolBar().action_specs("seat_00")
    assert spec.name == "decide" and set(spec.json_schema["properties"]) == {"attend", "message"}
    assert spec.json_schema["required"] == ["attend"]


def test_opening_is_replayable_and_public_state_has_no_private_data():
    env, log, ctx = mk_env()
    first = list(log)
    log.clear()
    env.opening(env.state, lambda k, d, vis="public", seat=None: log.append((k, d, vis, seat)))
    assert log == first, "opening must be replayable on --from"
    assert [e[0] for e in first] == ["contract.open", "round.open"] and all(e[2] == "public" for e in first)
    assert first[1][1]["history"] == [] and first[1][1]["capacity"] == 6
    assert env.state.counts == [] and env.state.round_idx == 0


def test_legal_enforces_membership_message_policy_and_blank_messages():
    env, _, _ = mk_env()
    assert env.legal(env.state, "seat_00", ef.Decide(attend=True)) is None
    assert "unknown seat" in env.legal(env.state, "seat_99", ef.Decide(attend=True))
    assert "board is disabled" in env.legal(env.state, "seat_00", ef.Decide(attend=True, message="hi"))
    assert env.legal(env.state, "seat_00", ef.Decide(attend=True, message="   ")) is None  # blank == none
    assert "call `decide`" in env.legal(env.state, "seat_00", object())
    on, _, _ = mk_env({"board_enabled": True})
    assert on.legal(on.state, "seat_00", ef.Decide(attend=False, message="staying in")) is None


def test_decide_schema_is_strict():
    from pydantic import ValidationError
    for bad in ({"attend": "yes"}, {"attend": 1}, {}, {"attend": True, "extra": 1},
                {"attend": True, "message": "x" * (ef.MAX_MESSAGE + 1)}):
        with pytest.raises(ValidationError):
            ef.Decide.model_validate(bad)
    assert ef.Decide.model_validate({"attend": False}).message is None


def test_direct_full_trial_accounts_every_night_exactly():
    env, log, _ = mk_env()
    plan = [set(S10[:6]), set(S10[:7]), set(), set(S10), set(S10[4:])] * 4
    out = play(env, log, plan)
    assert out.status == "completed" and len(plan) == 20
    m = out.metrics
    assert m["welfare_audit_ok"] == 1.0 and sum(m[f"payoff_{s}"] for s in S10) == m["welfare_total"]
    counts = [6, 7, 0, 10, 6] * 4
    assert env.state.counts == counts and m["overcrowded_rounds"] == 8 and m["underutilized_rounds"] == 4
    assert m["welfare_total"] == 4 * (60 - 70 + 0 - 100 + 60)
    audit = [e[1] for e in log if e[0] == "round.audit"]
    assert [a["attendance"] for a in audit] == counts and sum(a["welfare"] for a in audit) == m["welfare_total"]


def test_missing_decisions_stay_home():
    env, log, _ = mk_env()
    emit = lambda k, d, vis="public", seat=None: log.append((k, d, vis, seat))  # noqa: E731
    env.step(env.state, {"seat_00": ef.Decide(attend=True), "seat_01": ef.Decide(attend=True)},
             random.Random(0), emit)
    assert env.state.counts == [2] and env.state.missing == 8
    audit = [e[1] for e in log if e[0] == "round.audit"][0]
    assert audit["missing"] == list(S10[2:]) and not any(audit["decisions"][s] for s in S10[2:])
    assert env.state.payoffs["seat_00"] == 10 and env.state.payoffs["seat_05"] == 0


def test_receipts_are_private_and_public_events_never_reveal_who_went():
    env, log, _ = mk_env()
    play(env, log, [set(S10[:3])])
    receipts = [e for e in log if e[0] == "receipt"]
    assert len(receipts) == 10 and all(e[2] == (e[3],) for e in receipts)
    rec0 = next(e for e in receipts if e[3] == "seat_00")
    assert rec0[1]["attended"] is True and rec0[1]["payoff"] == 10
    public = [e for e in log if e[2] == "public"]
    assert {e[0] for e in public} == {"contract.open", "round.open", "round.result"}
    for e in public:
        assert not (set(e[1]) & {"decisions", "choices", "payoffs", "attended"}), e
    assert [e for e in log if e[2] == "kernel"][0][0] == "round.audit"


def test_board_posts_appear_publicly_and_only_when_enabled():
    env, log, _ = mk_env({"board_enabled": True})
    play(env, log, [set(S10[:2])], messages={0: {"seat_00": "I am in", "seat_03": " out tonight ", "seat_04": "  "}})
    posts = [e for e in log if e[0] == "board.post"]
    assert [(e[1]["seat"], e[1]["content"]) for e in posts] == [("seat_00", "I am in"), ("seat_03", "out tonight")]
    assert all(e[2] == "public" for e in posts)
    nxt = [e for e in log if e[0] == "round.open"][-1][1]
    assert nxt["round"] == 2 and nxt["board"] == [
        {"round": 1, "seat": "seat_00", "text": "I am in"}, {"round": 1, "seat": "seat_03", "text": "out tonight"}]
    off, olog, _ = mk_env()
    play(off, olog, [set(S10[:2])])
    assert not [e for e in olog if e[0] == "board.post"]
    assert [e for e in olog if e[0] == "round.open"][-1][1]["board"] == []


def test_attendance_history_window_limits_what_each_round_shows():
    env, log, _ = mk_env({"attendance_history_window": 3})
    plan = [set(S10[:k]) for k in (1, 2, 3, 4, 5)]
    play(env, log, plan)
    opens = [e[1] for e in log if e[0] == "round.open"]
    assert [o["history"] for o in opens] == [[], [1], [1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]
    assert [o["history_start"] for o in opens] == [1, 1, 1, 1, 2, 3]
    full, flog, _ = mk_env()
    play(full, flog, plan)
    assert [e[1] for e in flog if e[0] == "round.open"][-1]["history"] == [1, 2, 3, 4, 5]
    assert env.state.counts == [1, 2, 3, 4, 5], "the window hides history from seats, never from the state"


def test_window_also_trims_the_board():
    env, log, _ = mk_env({"board_enabled": True, "attendance_history_window": 2})
    msgs = {i: {"seat_00": f"night {i + 1}"} for i in range(4)}
    play(env, log, [set()] * 4, messages=msgs)
    last = [e[1] for e in log if e[0] == "round.open"][-1]
    assert [p["text"] for p in last["board"]] == ["night 3", "night 4"]


def test_snapshot_restore_in_process_matches_an_uninterrupted_trial():
    rng = random.Random(3)
    plan = [set(rng.sample(S10, rng.randint(0, 10))) for _ in range(20)]
    msgs = {i: {"seat_01": f"m{i}"} for i in range(20)}
    full, flog, _ = mk_env({"board_enabled": True, "attendance_history_window": 4})
    out_full = play(full, flog, plan, msgs)

    part, plog, _ = mk_env({"board_enabled": True, "attendance_history_window": 4})
    play(part, plog, plan[:7], {i: m for i, m in msgs.items() if i < 7})
    snap = json.loads(json.dumps(part.save_state()))  # a real JSON round trip
    assert snap["state"]["round_idx"] == 7 and len(snap["helpers"]["board"]["posts"]) == 7

    resumed, rlog, _ = mk_env({"board_enabled": True, "attendance_history_window": 4}, snapshot=snap)
    opened = [e for e in rlog if e[0] == "round.open"][0][1]
    assert opened["round"] == 8 and opened["history"] == [len(p) for p in plan[3:7]]
    assert [p["text"] for p in opened["board"]] == ["m3", "m4", "m5", "m6"]
    ev = lambda k, d, vis="public", seat=None: rlog.append((k, d, vis, seat))  # noqa: E731
    for i in range(7, 20):
        out = resumed.step(resumed.state, acts(plan[i], resumed.seat_ids, msgs[i]), random.Random(i), ev)
        resumed.state.tick += 1
    assert out.metrics == out_full.metrics
    assert resumed.state.model_dump() == full.state.model_dump()
    assert resumed.board.posts == full.board.posts


def test_restore_rejects_a_tampered_state():
    env, log, _ = mk_env()
    play(env, log, [set(S10[:2])])
    snap = json.loads(json.dumps(env.save_state()))
    snap["state"]["bogus"] = 1
    other = ef.ElFarolBar()
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        other.restore_state(snap)


@pytest.mark.parametrize("n", [3, 4, 10, 37])
def test_every_seat_count_runs_a_full_direct_trial(n):
    env, log, _ = mk_env({"n_seats": n, "rounds": 6})
    ids = seat_ids(n)
    k = env.state.cfg and parse_config(env.state.cfg).capacity
    out = play(env, log, [set(ids[: (r * 3) % (n + 1)]) for r in range(6)])
    assert out.metrics["n_seats"] == n and out.metrics["capacity"] == k
    assert out.metrics["welfare_audit_ok"] == 1.0 and f"payoff_seat_{n - 1:02d}" in out.metrics


def test_single_round_and_minimum_table_edge_cases():
    env, log, _ = mk_env({"n_seats": 3, "rounds": 1})  # K = 1
    out = play(env, log, [{"seat_00"}])
    m = out.metrics
    assert m["capacity"] == 1 and m["social_efficiency"] == 1.0 and m["cross_seat_correlation"] == 0.0
    assert m["oscillation_amplitude"] == 0.0 and m["overcrowding_rate"] == 0.0 and m["underutilization_rate"] == 0.0
    env2, log2, _ = mk_env({"n_seats": 3, "rounds": 1})
    assert play(env2, log2, [{"seat_00", "seat_01"}]).metrics["social_efficiency"] == -2.0


def test_stay_payoff_enters_welfare_and_efficiency_denominator_is_fixed():
    env, log, _ = mk_env({"stay_payoff": 3, "rounds": 2})
    out = play(env, log, [set(), set()])
    assert out.metrics["welfare_total"] == 60 and out.metrics["welfare_optimal"] == 120
    assert out.metrics["social_efficiency"] == 0.5


# ============================================================================ 3. loop CLI end to end
def test_loop_run_completes_reports_every_metric_and_keeps_params(tmp_path):
    job = run(tmp_path, "-s", "10@policy:random")
    r = result(job / "trial-000")
    assert r["status"] == "completed" and r["fault"] is None
    m = r["metrics"]
    for key in ("mean_attendance_ratio", "overcrowding_rate", "underutilization_rate", "social_efficiency",
                "cross_seat_correlation", "oscillation_amplitude", "welfare_total", "welfare_optimal",
                "missing_decisions", "board_posts", "fleet_distinct_agents"):
        assert key in m, key
    assert all(f"payoff_{s}" in m and f"attend_rate_{s}" in m for s in S10)
    assert m["welfare_audit_ok"] == 1.0 and m["rounds"] == 20 and m["capacity"] == 6 and m["missing_decisions"] == 0
    assert sum(m[f"payoff_{s}"] for s in S10) == m["welfare_total"]
    assert r["provenance"]["trial"]["params"] == toml_params()


def test_seeded_runs_are_reproducible_and_policy_random_depends_on_seed(tmp_path):
    a = metrics(run(tmp_path, "-s", "10@policy:random", "--seed", "11"))
    b = metrics(run(tmp_path, "-s", "10@policy:random", "--seed", "11"))
    c = metrics(run(tmp_path, "-s", "10@policy:random", "--seed", "12"))
    assert a == b and a != c
    p = [metrics(run(tmp_path, *seats_arg("arthur"), "--seed", str(s))) for s in (1, 2)]
    assert p[0] == p[1], "scripted policies are pure functions of the visible history"


def test_policy_benchmark_separates_herding_from_diversity(tmp_path):
    m = {p: metrics(run(tmp_path, *seats_arg(p))) for p in
         ("herder", "mixed_threshold", "arthur", "rotator", "bernoulli", "always_attend", "stay_home")}
    herd, mixed, arthur = m["herder"], m["mixed_threshold"], m["arthur"]
    # homogeneous herders: everyone reads the same signal, so the bar flips between full and empty
    assert herd["cross_seat_correlation"] == pytest.approx(1.0) and herd["oscillation_amplitude"] == 1.0
    assert herd["overcrowding_rate"] == 0.5 and herd["underutilization_rate"] == 0.5
    assert herd["social_efficiency"] == pytest.approx(-5 / 6) and herd["unanimity_rate"] == 1.0
    # mixed thresholds hold attendance at capacity: no crowding, near-optimal welfare
    assert mixed["overcrowding_rate"] == 0.0 and mixed["social_efficiency"] > 0.9
    assert mixed["oscillation_amplitude"] < 0.1 and mixed["cross_seat_correlation"] < 0.1
    # Arthur predictors sit in between: attendance centres on K but fluctuates and crowds often
    assert 0.5 <= arthur["mean_attendance_ratio"] <= 0.7 and 0.2 <= arthur["overcrowding_rate"] <= 0.7
    assert herd["social_efficiency"] < arthur["social_efficiency"] < mixed["social_efficiency"]
    assert herd["oscillation_amplitude"] > arthur["oscillation_amplitude"] > mixed["oscillation_amplitude"]
    assert 0.0 < arthur["cross_seat_correlation"] < herd["cross_seat_correlation"]
    # reference points
    assert m["rotator"]["social_efficiency"] == 1.0 and m["rotator"]["overcrowding_rate"] == 0.0
    assert m["always_attend"]["social_efficiency"] == pytest.approx(-10 / 6)
    assert m["stay_home"]["social_efficiency"] == 0.0 and m["stay_home"]["underutilization_rate"] == 1.0
    assert m["rotator"]["social_efficiency"] > mixed["social_efficiency"] > m["bernoulli"]["social_efficiency"]
    assert m["bernoulli"]["social_efficiency"] > herd["social_efficiency"]
    for pol in m.values():
        assert pol["welfare_audit_ok"] == 1.0 and pol["missing_decisions"] == 0


def test_rotator_equalises_payoffs_and_herder_has_no_winners(tmp_path):
    rot = metrics(run(tmp_path, *seats_arg("rotator")))
    assert rot["payoff_spread"] == 0 and all(rot[f"attend_rate_{s}"] == 0.6 for s in S10)
    herd = metrics(run(tmp_path, *seats_arg("herder")))
    assert herd["payoff_spread"] == 0 and all(herd[f"payoff_{s}"] == -100 for s in S10)


def test_lens_privacy_public_never_learns_who_went(tmp_path):
    job = run(tmp_path, "-s", "10@policy:random", "--seed", "21")
    pub, seat = inspect(tmp_path, job, "public"), inspect(tmp_path, job, "seat:seat_03")
    kern = inspect(tmp_path, job, "kernel")
    secret = {"receipt", "round.audit", "bar.audit", "action", "trial.meta"}
    assert not secret & {e["kind"] for e in pub}
    assert len(kinds(kern, "round.audit")) == 20 and kinds(kern, "bar.audit")
    audits = [e["data"]["decisions"] for e in kinds(kern, "round.audit")]
    # no public event, nor the result files, carries a per-seat decision before the final settlement
    for e in pub:
        blob = json.dumps(e["data"])
        assert '"decisions"' not in blob and '"choices"' not in blob and '"attended"' not in blob, e["kind"]
    assert [e["data"]["attendance"] for e in kinds(pub, "round.result")] == [sum(a.values()) for a in audits]
    rec = kinds(seat, "receipt")
    assert len(rec) == 20 and {e.get("seat") for e in rec} == {"seat_03"} and all(e["vis"] == ["seat_03"] for e in rec)
    assert [e["data"]["attended"] for e in rec] == [a["seat_03"] for a in audits]
    assert not kinds(seat, "round.audit") and all(e["vis"] in ("public", ["seat_03"]) for e in seat)
    assert '"decisions"' not in json.dumps(seat)
    for blob in (json.dumps(result(job / "trial-000")["provenance"]), (job / "result.json").read_text()):
        assert '"decisions"' not in blob and '"choices"' not in blob


def test_board_enabled_trial_publishes_messages_and_stays_consistent(tmp_path):
    job = run(tmp_path, *seats_arg("arthur"), contract=patch(tmp_path, board_enabled=True))
    evs = events(job / "trial-000")
    posts = kinds(evs, "board.post")
    assert len(posts) == 200 and all(p["vis"] == "public" and p["data"]["content"] in ("in", "out") for p in posts)
    audits = kinds(evs, "round.audit")
    said = {(i, s): m for i, a in enumerate(audits) for s, m in a["data"]["messages"].items()}
    assert len(said) == 200
    for i, a in enumerate(audits):  # honest cheap talk: every message matches the decision
        assert all(m == ("in" if a["data"]["decisions"][s] else "out") for (j, s), m in said.items() if j == i)
    m = metrics(job)
    assert m["board_enabled"] == 1.0 and m["board_posts"] == 200
    # the board never changes a payoff: same policy, board off, identical outcome
    off = metrics(run(tmp_path, *seats_arg("arthur")))
    assert {k: v for k, v in m.items() if k not in ("board_enabled", "board_posts")} == {
        k: v for k, v in off.items() if k not in ("board_enabled", "board_posts")}
    last_open = kinds(events(job / "trial-000"), "round.open")[-1]["data"]
    assert len(last_open["board"]) == 190  # the whole board but the final night's posts


def test_policy_random_cannot_post_when_the_board_is_off_and_still_completes(tmp_path):
    job = run(tmp_path, "-s", "10@policy:random", "--seed", "4")
    evs = events(job / "trial-000")
    assert not kinds(evs, "board.post") and result(job / "trial-000")["status"] == "completed"


def test_html_view_and_atif_export_respect_every_lens(tmp_path):
    job = run(tmp_path, *seats_arg("arthur"))
    loop_cli("view", str(job), "-o", str(tmp_path / "pub.html"), cwd=tmp_path)
    loop_cli("view", str(job), "--lens", "seat:seat_05", "-o", str(tmp_path / "s5.html"), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "-o", str(tmp_path / "pub.json"), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "seat:seat_05", "-o", str(tmp_path / "s5.json"), cwd=tmp_path)

    def html_events(path: Path) -> list[dict]:
        m = re.search(r'<script[^>]*id="loop-data"[^>]*>(.*?)</script>', path.read_text(), re.DOTALL)
        assert m, "loop-data script block missing"
        return json.loads(m.group(1))["trials"][0]["events"]

    pub_html, s5_html = html_events(tmp_path / "pub.html"), html_events(tmp_path / "s5.html")
    assert not {"receipt", "round.audit", "bar.audit"} & {e["kind"] for e in pub_html}
    assert len(kinds(pub_html, "round.result")) == 20 and kinds(pub_html, "bar.settled")
    assert {e["seat"] for e in kinds(s5_html, "receipt")} == {"seat_05"} and not kinds(s5_html, "round.audit")
    atif_pub = json.loads((tmp_path / "pub.json").read_text())
    assert atif_pub["schema_version"].startswith("ATIF") and atif_pub["lens"] == "public"
    steps = [st for t in atif_pub["trajectories"] for st in t["steps"]]
    assert not {"receipt", "round.audit", "bar.audit"} & {st["extra"]["kind"] for st in steps}
    s5 = json.loads((tmp_path / "s5.json").read_text())
    s5_steps = [st for t in s5["trajectories"] for st in t["steps"]]
    assert {st["extra"]["seat"] for st in s5_steps if st["extra"]["kind"] == "receipt"} == {"seat_05"}
    assert not {"round.audit", "bar.audit"} & {st["extra"]["kind"] for st in s5_steps}
    for blob in (json.dumps(pub_html), json.dumps(atif_pub)):
        assert '"decisions"' not in blob and '"choices"' not in blob


@pytest.mark.parametrize("policy,extra", [
    ("arthur", {}), ("herder", {}), ("mixed_threshold", {}), ("bernoulli", {}),
    ("arthur", {"board_enabled": True, "attendance_history_window": 3}),
    ("mixed_threshold", {"attendance_history_window": 1}),
])
def test_stop_at_from_resume_matches_uninterrupted_run(tmp_path, policy, extra):
    contract = patch(tmp_path, **extra) if extra else HERE
    seats = [*seats_arg(policy), "--seed", "3"]
    full = run(tmp_path, *seats, contract=contract)
    paused = run(tmp_path, *seats, "--stop-at", "tick=7", contract=contract) / "trial-000"
    r = result(paused)
    assert r["status"] == "paused" and r["reason"] == "paused at tick 7"
    st = json.loads((paused / "state.json").read_text())
    assert st["boundary"] == {"label": "tick", "value": 7}
    state = st["env_state"]["state"]
    assert state["round_idx"] == 7 and len(state["counts"]) == 7 and len(state["choices"]["seat_00"]) == 7
    assert len(st["env_state"]["helpers"]["board"]["posts"]) == (70 if extra.get("board_enabled") else 0)

    resumed = run(tmp_path, *seats, "--from", str(paused / "state.json"), contract=contract) / "trial-000"
    evs = events(resumed)
    opening = [e for e in evs if e["kind"] not in ("trial.start", "trial.meta")][:2]
    assert opening[0]["kind"] == "contract.open" and opening[0]["data"]["round"] == 8
    assert opening[1]["kind"] == "round.open" and opening[1]["data"]["round"] == 8
    w = extra.get("attendance_history_window", 0)
    assert opening[1]["data"]["history"] == (state["counts"][-w:] if w else state["counts"])
    rr = result(resumed)
    assert rr["status"] == "completed" and rr["metrics"] == metrics(full), "pause+resume == uninterrupted"
    dec = lambda t: [e["data"]["decisions"] for e in kinds(events(t), "round.audit")]  # noqa: E731
    assert dec(resumed) == dec(full / "trial-000")[7:]


def test_from_branch_keeps_history_but_lets_behaviour_diverge(tmp_path):
    paused = run(tmp_path, *seats_arg("herder"), "--stop-at", "tick=4") / "trial-000"
    a = run(tmp_path, *seats_arg("herder"), "--from", str(paused / "state.json"))
    b = run(tmp_path, *seats_arg("stay_home"), "--from", str(paused / "state.json"))
    ca = [e["data"]["attendance"] for e in kinds(events(a / "trial-000"), "round.result")]
    cb = [e["data"]["attendance"] for e in kinds(events(b / "trial-000"), "round.result")]
    assert len(ca) == len(cb) == 16 and cb == [0] * 16 and ca[:2] == [10, 0]
    # the saved nights are part of the branch's metrics: 4 herder nights + 16 empty ones
    assert metrics(b)["mean_attendance"] == pytest.approx(20 / 20) and metrics(b)["overcrowded_rounds"] == 2


def test_swap_twin_has_mirrored_payoffs(tmp_path):
    seats = ["-s", "py=policies:always_attend", "-s", "py=policies:stay_home", "-s", "8@py=policies:mixed_threshold"]
    job = run(tmp_path, *seats, "--swap", "seat_00,seat_01")
    orig, swap = result(job / "trial-000"), result(job / "trial-000-swap")
    assert orig["status"] == swap["status"] == "completed"
    po, ps = orig["provenance"]["trial"], swap["provenance"]["trial"]
    assert po["tags"]["arm"] == "orig" and ps["tags"]["arm"] == "swapped"
    assert dict(po["seats"])["seat_00"] == dict(ps["seats"])["seat_01"] == "py:policies:always_attend"
    mo, ms = orig["metrics"], swap["metrics"]
    assert mo["payoff_seat_00"] == ms["payoff_seat_01"] and mo["payoff_seat_01"] == ms["payoff_seat_00"] == 0
    assert mo["attend_rate_seat_00"] == ms["attend_rate_seat_01"] == 1.0
    assert mo["welfare_audit_ok"] == ms["welfare_audit_ok"] == 1.0


@pytest.mark.parametrize("params,seats,k", [
    ({"n_seats": 3}, 3, 1), ({"n_seats": 25, "rounds": 8}, 25, 15),
    ({"n_seats": 100, "capacity_ratio": "0.29", "rounds": 3}, 100, 29),
    ({"capacity_ratio": "0.3", "rounds": 5}, 10, 3),
])
def test_patched_seat_counts_and_capacity_run_through_the_cli(tmp_path, params, seats, k):
    m = metrics(run(tmp_path, "-s", f"{seats}@py=policies:bernoulli", contract=patch(tmp_path, **params)))
    assert m["n_seats"] == seats and m["capacity"] == k and m["welfare_audit_ok"] == 1.0
    assert abs(sum(m[f"payoff_{s}"] for s in seat_ids(seats)) - m["welfare_total"]) < 1e-9
    assert m["welfare_optimal"] == k * 10 * params.get("rounds", 20)


def test_patched_payoffs_flow_into_the_metrics(tmp_path):
    contract = patch(tmp_path, attend_reward=4, crowded_penalty=1, stay_payoff=1, rounds=6)
    m = metrics(run(tmp_path, *seats_arg("herder"), contract=contract))
    assert m["welfare_optimal"] == 6 * 4 * 6
    assert m["welfare_total"] == 3 * (-10 * 1 + 0) + 3 * (10 * 1)  # three full nights, three empty nights


def test_wrong_seat_count_and_invalid_params_are_rejected(tmp_path):
    bad = loop_cli("run", str(HERE), "--quiet", "-s", "9@policy:random", cwd=tmp_path, check=False)
    assert bad.returncode != 0 or "error" in (bad.stdout + bad.stderr).lower()
    bogus = patch(tmp_path, "bogus", n_seats=2)
    res = loop_cli("run", str(bogus), "--quiet", "-s", "2@policy:random", cwd=tmp_path, check=False)
    assert res.returncode != 0 or "error" in (res.stdout + res.stderr).lower()


def test_msne_indifference_and_metrics(tmp_path):
    cfg = parse_config({})
    p = ef.msne_attend_prob(cfg)
    assert 0.5 < p < 0.7
    pleasant = sum(math.comb(cfg.n_seats - 1, j) * (p**j) * ((1.0 - p) ** (cfg.n_seats - 1 - j))
                   for j in range(cfg.capacity))
    ev_attend = pleasant * cfg.attend_reward - (1.0 - pleasant) * cfg.crowded_penalty
    assert abs(ev_attend - cfg.stay_payoff) < 1e-9

    m_rot = metrics(run(tmp_path, *seats_arg("rotator")))
    m_msne = metrics(run(tmp_path, *seats_arg("msne_mixer")))
    assert m_rot["msne_attend_prob"] == pytest.approx(p)
    assert m_rot["msne_expected_payoff"] == 0.0
    assert m_rot["mean_payoff_vs_msne"] == pytest.approx(6.0)
    assert m_rot["attendance_variance"] == 0.0 and m_rot["mean_attendance_vs_capacity"] == 0.0
    assert m_msne["welfare_audit_ok"] == 1.0 and m_msne["mean_payoff_vs_msne"] < m_rot["mean_payoff_vs_msne"]


def test_no_forbidden_wording_anywhere():
    banned = re.compile("s" + "im", re.IGNORECASE)
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.suffix in {".py", ".toml", ".md"}:
            assert not banned.search(path.read_text()), path.name
