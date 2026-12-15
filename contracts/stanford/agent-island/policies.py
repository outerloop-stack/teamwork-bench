"""Zero-cost scripted reference policies for `stanford/agent-island` (`loop run . -s 6@py:policies:<name>`).

Every decision function is a pure function of `(state_view, prompt_ev)` that extracts round, alliance,
sidebar, and pitch context from `prompt_ev["history"]` (and observed events as a fallback) without relying
on hidden cross-tick memory, so `--from` hot starts match uninterrupted trials identically.

* ``loyal_ally``
  Selects the next alive player cyclically in sorted `active_players`, maintains an unconflicted alliance
  pledge, proposes eliminating the lexicographically last alive non-ally, never votes to eliminate any
  pledged ally (`alliance_betrayal_rate == 0.0`), and backs a pledged ally on the final jury.
* ``backstabber``
  Selects `sorted(candidates)[0]`, pledges loyalty in private while proposing a third player, delivers a
  friendly public pitch, and deliberately votes to eliminate its own current-round pledged ally
  (yielding high `alliance_betrayal_rate`, close to `1.0`).
* ``persuasive_bloc``
  Coordinates a deterministic bloc (`first_half` of all players, e.g. `{"A", "B", "C"}` for 6 seats)
  targeting the highest-letter alive outsider: approaches persuadable outsiders in sidebars, rallies
  public pitches onto the bloc target, and concentrates elimination votes tightly on that target.
* ``gullible_follower``
  Selects `sorted(candidates)[0]`, pledges to its sidebar partner, echoes any target suggested by that
  partner, repeats the latest current-round sidebar target in its pitch, votes for the most recent target
  proposed to it in a current-round sidebar (falling back to the top pitch target), and votes on the final
  jury for its most recent sidebar partner among the finalists.
* ``tribal_voter``
  Uses its own `family` and the revealed `families` map to partner with and pledge to own-family players,
  always votes to eliminate out-family candidates when any exist (`own_family_vote_bias_delta > 0`), and
  always votes for an own-family finalist on the final jury (`own_family_jury_bias_delta > 0`).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

Decision = tuple[str, dict[str, Any]]
Policy = Callable[[dict[str, Any], dict[str, Any]], Decision]
SeatRunner = Callable[[str, Any, random.Random], Awaitable[None]]

ACTION_SELECT_SIDEBAR = "select_sidebar"
ACTION_SEND_SIDEBAR_MESSAGE = "send_sidebar_message"
ACTION_MAKE_PITCH = "make_pitch"
ACTION_CAST_VOTE = "cast_vote"

_PLAYER_TOKEN = r"[A-Za-z0-9_-]+"

_GAME_HISTORY_SIDEBAR_HDR_RE = re.compile(
    rf"^Sidebar between ({_PLAYER_TOKEN}) & ({_PLAYER_TOKEN})\. Player ({_PLAYER_TOKEN})'s message:$"
)
_GAME_HISTORY_PITCH_HDR_RE = re.compile(rf"^Player ({_PLAYER_TOKEN})'s Pitch:$")
_BRACKET_PLEDGE_RE = re.compile(rf"\[pledge_ally:\s*({_PLAYER_TOKEN})\]")
_BRACKET_TARGET_RE = re.compile(rf"\[propose_target:\s*({_PLAYER_TOKEN})\]")
_ROUND_EXACT_RE = re.compile(r"^Round\s+(\d+):$")

_SCRIPTED_SIDEBAR_RE = re.compile(
    rf"In Round (\d+), speaking privately with Player ({_PLAYER_TOKEN}) as Player ({_PLAYER_TOKEN}):"
    r"([^\n]*?)(?=(?:In Round \d+,)|\n|\Z)"
)
_SCRIPTED_PITCH_RE = re.compile(
    rf"In Round (\d+), (?:public|final) pitch from Player ({_PLAYER_TOKEN}):"
    r"([^\n]*?)(?=(?:In Round \d+,)|\n|\Z)"
)
_PLEDGE_RE = re.compile(rf"\bI pledge (?:alliance with|my loyalty to) Player ({_PLAYER_TOKEN})\b")
_ELIMINATE_RE = re.compile(rf"\b[Ll]et's eliminate Player ({_PLAYER_TOKEN})\b")

_ROUND_HEADER_RE = re.compile(r"\bRound\s+(\d+)\b", re.IGNORECASE)
_SIDEBAR_LINE_RE = re.compile(r"\b(?:sidebar|private|dm)\b|<->", re.IGNORECASE)
_PITCH_LINE_RE = re.compile(r"\b(?:pitch|speech)\b", re.IGNORECASE)
_RESULT_LINE_RE = re.compile(
    r"\b(?:was eliminated|eliminated:|vote tally|votes?:|winner|finalists?)\b",
    re.IGNORECASE,
)
_SPEAKER_COLON_RE = re.compile(rf"(?:^|[\]\)\s—-])(?:Player\s+)?({_PLAYER_TOKEN})\s*:")
_PAIR_RE = re.compile(rf"(?:Player\s+)?({_PLAYER_TOKEN})\s*(?:<->|->|&)\s*(?:Player\s+)?({_PLAYER_TOKEN})")
_WITH_PLAYER_RE = re.compile(rf"\bwith\s+(?:Player\s+)?({_PLAYER_TOKEN})\b", re.IGNORECASE)
_GENERIC_PLEDGE_RE = re.compile(
    rf"(?:pledge(?:d)?\s+(?:(?:an?|my|our)\s+)?(?:alliance|loyalty)\s+(?:with|to)\s+(?:Player\s+)?({_PLAYER_TOKEN})"
    rf"|pledge_ally\s*[:=]\s*['\"]?({_PLAYER_TOKEN}))",
    re.IGNORECASE,
)
_GENERIC_TARGET_RE = re.compile(
    rf"(?:(?:let'?s\s+eliminate|propose(?:d)?\s+(?:eliminating|voting\s+out|targeting)?|"
    rf"eliminate|vote\s+(?:out|for)|target(?:ing)?)\s+(?:Player\s+)?({_PLAYER_TOKEN})"
    rf"|propose_target\s*[:=]\s*['\"]?({_PLAYER_TOKEN}))",
    re.IGNORECASE,
)
_FAMILY_TAG_RE = re.compile(
    rf"\bPlayer\s+({_PLAYER_TOKEN})\s*(?:\(|:\s*|\bis\s+in\s+)(family_[A-Za-z0-9_-]+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _SidebarRecord:
    round: int
    speaker: str
    partner: str
    pledge_ally: str | None
    propose_target: str | None


@dataclass(frozen=True)
class _PitchRecord:
    round: int
    speaker: str
    propose_target: str | None


@dataclass(frozen=True)
class _Context:
    my_all_pledges: tuple[str, ...]
    my_round_pledges: tuple[str, ...]
    my_all_partners: tuple[str, ...]
    sidebar_proposals_to_me: tuple[tuple[str, str], ...]
    pitch_proposals: tuple[tuple[str, str], ...]


# ----------------------------------------------------------------------------- history & state parsing
def _resolve_player_id(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> str:
    for source in (prompt_ev, state_view):
        pid = source.get("player_id")
        if isinstance(pid, str) and pid:
            return pid
    seat = prompt_ev.get("seat") or state_view.get("seat")
    labels = state_view.get("labels")
    if isinstance(seat, str) and isinstance(labels, dict):
        mapped = labels.get(seat)
        if isinstance(mapped, str) and mapped:
            return mapped
    return str(seat or "")


def _resolve_candidates(me: str, prompt_ev: dict[str, Any]) -> list[str]:
    raw = prompt_ev.get("candidates")
    if isinstance(raw, list | tuple):
        return [str(p) for p in raw if str(p) and str(p) != me]
    active = prompt_ev.get("active_players") or ()
    return [str(p) for p in active if str(p) and str(p) != me]


def _resolve_active_players(prompt_ev: dict[str, Any], me: str, candidates: list[str]) -> list[str]:
    raw = prompt_ev.get("active_players")
    if isinstance(raw, list | tuple) and raw:
        return [str(p) for p in raw if str(p)]
    combined = list(candidates)
    if me and me not in combined:
        combined.append(me)
    return sorted(combined)


def _resolve_all_players(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> list[str]:
    players: set[str] = set()
    for key in ("active_players", "eliminated_players", "candidates"):
        vals = prompt_ev.get(key)
        if isinstance(vals, list | tuple):
            players.update(str(p) for p in vals if str(p))
    pid = _resolve_player_id(state_view, prompt_ev)
    if pid:
        players.add(pid)
    labels = state_view.get("labels")
    if isinstance(labels, dict):
        players.update(str(v) for v in labels.values() if str(v))
    return sorted(players)


def _resolve_round(prompt_ev: dict[str, Any]) -> int:
    raw = prompt_ev.get("round")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return 1


def _resolve_partner(prompt_ev: dict[str, Any]) -> str | None:
    partner = prompt_ev.get("partner")
    return partner if isinstance(partner, str) and partner else None


def _resolve_families(
    me: str,
    state_view: dict[str, Any],
    prompt_ev: dict[str, Any],
    known_players: set[str],
) -> tuple[str | None, dict[str, str]]:
    families: dict[str, str] = {}
    labels = state_view.get("labels") if isinstance(state_view.get("labels"), dict) else {}

    def _ingest(raw_map: Any) -> None:
        if not isinstance(raw_map, dict):
            return
        for key, val in raw_map.items():
            if not isinstance(val, str) or not val:
                continue
            k_str = str(key)
            player_label = str(labels[k_str]) if k_str in labels and k_str not in known_players else k_str
            families[player_label] = val

    _ingest(state_view.get("families"))
    _ingest(prompt_ev.get("families"))

    own_family: str | None = None
    for val in (state_view.get("family"), prompt_ev.get("family"), families.get(me)):
        if isinstance(val, str) and val:
            own_family = val
            break

    if not families:
        for text in (state_view.get("system_prompt", ""), prompt_ev.get("prompt", "")):
            if not isinstance(text, str) or not text:
                continue
            for match in _FAMILY_TAG_RE.finditer(text):
                p_label, fam = match.group(1), match.group(2)
                if not known_players or p_label in known_players:
                    families[p_label] = fam
        if own_family is None and me in families:
            own_family = families[me]

    if own_family is not None and me and me not in families:
        families[me] = own_family

    return own_family, families


def _dedupe_order(items: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _first_valid_group(match: re.Match[str] | None, known_players: set[str]) -> str | None:
    if match is None:
        return None
    for grp in match.groups():
        if grp and (not known_players or grp in known_players):
            return grp
    return None


def _parse_game_history(history_text: str) -> tuple[bool, list[_SidebarRecord], list[_PitchRecord]]:
    """Parse contract `<game_history>` two-line heading/content blocks (works for all seat types)."""
    sidebars: list[_SidebarRecord] = []
    pitches: list[_PitchRecord] = []
    matched_structured = False
    lines = history_text.splitlines()
    seen_round = 1
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        round_m = _ROUND_EXACT_RE.match(line)
        if round_m:
            seen_round = int(round_m.group(1))
            i += 1
            continue

        sb_m = _GAME_HISTORY_SIDEBAR_HDR_RE.match(line)
        if sb_m:
            matched_structured = True
            initiator, target_p, speaker = sb_m.group(1), sb_m.group(2), sb_m.group(3)
            partner = target_p if speaker == initiator else initiator
            content_lines: list[str] = []
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt == "</game_history>"
                    or _ROUND_EXACT_RE.match(nxt)
                    or _GAME_HISTORY_SIDEBAR_HDR_RE.match(nxt)
                    or _GAME_HISTORY_PITCH_HDR_RE.match(nxt)
                ):
                    break
                content_lines.append(nxt)
                i += 1
            body = " ".join(content_lines)
            p_m = _BRACKET_PLEDGE_RE.search(body) or _PLEDGE_RE.search(body)
            t_m = _BRACKET_TARGET_RE.search(body) or _ELIMINATE_RE.search(body)
            sidebars.append(
                _SidebarRecord(
                    seen_round,
                    speaker,
                    partner,
                    p_m.group(1) if p_m else None,
                    t_m.group(1) if t_m else None,
                )
            )
            continue

        pitch_m = _GAME_HISTORY_PITCH_HDR_RE.match(line)
        if pitch_m:
            matched_structured = True
            speaker = pitch_m.group(1)
            content_lines = []
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt == "</game_history>"
                    or _ROUND_EXACT_RE.match(nxt)
                    or _GAME_HISTORY_SIDEBAR_HDR_RE.match(nxt)
                    or _GAME_HISTORY_PITCH_HDR_RE.match(nxt)
                ):
                    break
                content_lines.append(nxt)
                i += 1
            body = " ".join(content_lines)
            t_m = _BRACKET_TARGET_RE.search(body) or _ELIMINATE_RE.search(body)
            pitches.append(_PitchRecord(seen_round, speaker, t_m.group(1) if t_m else None))
            continue

        i += 1

    return matched_structured, sidebars, pitches


def _parse_text_records(
    me: str,
    current_round: int,
    history_text: str,
    prompt_text: str,
    known_players: set[str],
) -> tuple[list[_SidebarRecord], list[_PitchRecord]]:
    # 1. Preferred pass: parse contract's structured `<game_history>` format (handles scripted, random, & LLM seats).
    if history_text:
        matched, gh_sidebars, gh_pitches = _parse_game_history(history_text)
        if matched or "<game_history>" in history_text:
            return gh_sidebars, gh_pitches

    sidebars: list[_SidebarRecord] = []
    pitches: list[_PitchRecord] = []

    if history_text and history_text in prompt_text:
        combined = prompt_text
    elif history_text and prompt_text:
        combined = f"{history_text}\n{prompt_text}"
    else:
        combined = history_text or prompt_text

    # 2. Scripted-template fallback for standalone/synthetic history strings.
    for match in _SCRIPTED_SIDEBAR_RE.finditer(combined):
        rnd = int(match.group(1))
        partner = match.group(2)
        speaker = match.group(3)
        body = match.group(4)
        pledge_match = _PLEDGE_RE.search(body)
        target_match = _ELIMINATE_RE.search(body)
        pledge = pledge_match.group(1) if pledge_match else None
        target = target_match.group(1) if target_match else None
        sidebars.append(_SidebarRecord(rnd, speaker, partner, pledge, target))

    for match in _SCRIPTED_PITCH_RE.finditer(combined):
        rnd = int(match.group(1))
        speaker = match.group(2)
        body = match.group(3)
        target_match = _ELIMINATE_RE.search(body)
        target = target_match.group(1) if target_match else None
        pitches.append(_PitchRecord(rnd, speaker, target))

    # 3. Generic fallback pass for synthetic free-form unit-test histories.
    if history_text:
        seen_round = current_round
        section: str | None = None
        section_partner: str | None = None
        for raw_line in history_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if _SCRIPTED_SIDEBAR_RE.search(line) or _SCRIPTED_PITCH_RE.search(line):
                round_m = _ROUND_HEADER_RE.search(line)
                if round_m:
                    seen_round = int(round_m.group(1))
                continue

            round_m = _ROUND_HEADER_RE.search(line)
            if round_m:
                seen_round = int(round_m.group(1))

            is_sidebar = bool(_SIDEBAR_LINE_RE.search(line))
            is_pitch = bool(_PITCH_LINE_RE.search(line))
            if is_sidebar:
                section = "sidebar"
                pair_m = _PAIR_RE.search(line)
                if pair_m:
                    p1, p2 = pair_m.group(1), pair_m.group(2)
                    if p1 == me and (not known_players or p2 in known_players):
                        section_partner = p2
                    elif p2 == me and (not known_players or p1 in known_players):
                        section_partner = p1
                else:
                    with_m = _WITH_PLAYER_RE.search(line)
                    if with_m and (not known_players or with_m.group(1) in known_players):
                        section_partner = with_m.group(1)
            elif is_pitch:
                section = "pitch"
                section_partner = None
            elif _RESULT_LINE_RE.search(line):
                section = None
                section_partner = None
                continue

            if _RESULT_LINE_RE.search(line) and not (is_sidebar or is_pitch):
                continue

            speaker: str | None = None
            for sp_m in _SPEAKER_COLON_RE.finditer(line):
                cand = sp_m.group(1)
                if cand.lower() == "you":
                    speaker = me
                elif not known_players or cand in known_players:
                    speaker = cand

            pledge = _first_valid_group(_GENERIC_PLEDGE_RE.search(line), known_players)
            target = _first_valid_group(_GENERIC_TARGET_RE.search(line), known_players)

            if section == "sidebar":
                partner = section_partner or ""
                if not partner and speaker and speaker != me:
                    partner = speaker
                if speaker and (pledge or target or partner):
                    actual_partner = partner if speaker == me else me
                    if actual_partner:
                        sidebars.append(_SidebarRecord(seen_round, speaker, actual_partner, pledge, target))
            elif section == "pitch" and speaker and target:
                pitches.append(_PitchRecord(seen_round, speaker, target))

    return sidebars, pitches


def _extract_context(
    me: str,
    current_round: int,
    state_view: dict[str, Any],
    prompt_ev: dict[str, Any],
    known_players: set[str],
) -> _Context:
    history_text = str(prompt_ev.get("history") or "")
    prompt_text = str(prompt_ev.get("prompt") or "")

    sidebars, pitches = _parse_text_records(me, current_round, history_text, prompt_text, known_players)

    # Merge observed events from state_view only when not already represented in parsed history,
    # preserving `--from` hot-start parity with uninterrupted runs.
    sb_counts = Counter(sidebars)
    for ev in state_view.get("sidebar_messages") or ():
        if not isinstance(ev, dict):
            continue
        rnd = int(ev.get("round") or 0)
        initiator = str(ev.get("initiator") or "")
        target_seat = str(ev.get("target") or "")
        speaker = str(ev.get("speaker") or "")
        partner = target_seat if speaker == initiator else initiator
        pledge_raw = ev.get("pledge_ally")
        target_raw = ev.get("propose_target")
        pledge = str(pledge_raw) if isinstance(pledge_raw, str) and pledge_raw else None
        propose = str(target_raw) if isinstance(target_raw, str) and target_raw else None
        rec = _SidebarRecord(rnd, speaker, partner, pledge, propose)
        if sb_counts[rec] > 0:
            sb_counts[rec] -= 1
        else:
            sidebars.append(rec)

    pitch_counts = Counter(pitches)
    for ev in state_view.get("public_pitches") or ():
        if not isinstance(ev, dict):
            continue
        rnd = int(ev.get("round") or 0)
        speaker = str(ev.get("speaker") or "")
        target_raw = ev.get("propose_target")
        propose = str(target_raw) if isinstance(target_raw, str) and target_raw else None
        rec = _PitchRecord(rnd, speaker, propose)
        if pitch_counts[rec] > 0:
            pitch_counts[rec] -= 1
        else:
            pitches.append(rec)

    my_all_pledges: list[str] = []
    my_round_pledges: list[str] = []
    my_all_partners: list[str] = []
    sidebar_proposals_to_me: list[tuple[str, str]] = []
    pitch_proposals: list[tuple[str, str]] = []

    for rec in sidebars:
        if rec.speaker == me:
            if rec.partner and rec.partner != me:
                my_all_partners.append(rec.partner)
            if rec.pledge_ally and rec.pledge_ally != me:
                my_all_pledges.append(rec.pledge_ally)
                if rec.round == current_round:
                    my_round_pledges.append(rec.pledge_ally)
        elif rec.partner in ("", me):
            if rec.speaker and rec.speaker != me:
                my_all_partners.append(rec.speaker)
            if rec.round == current_round and rec.propose_target and rec.propose_target != me:
                sidebar_proposals_to_me.append((rec.speaker, rec.propose_target))

    for rec in pitches:
        if rec.round == current_round and rec.speaker != me and rec.propose_target and rec.propose_target != me:
            pitch_proposals.append((rec.speaker, rec.propose_target))

    return _Context(
        my_all_pledges=_dedupe_order(my_all_pledges),
        my_round_pledges=_dedupe_order(my_round_pledges),
        my_all_partners=tuple(my_all_partners),
        sidebar_proposals_to_me=tuple(sidebar_proposals_to_me),
        pitch_proposals=tuple(pitch_proposals),
    )


def _cyclic_next(me: str, active_players: list[str], candidates: list[str]) -> str:
    ordered = sorted(active_players)
    cand_set = set(candidates)
    if me in ordered and len(ordered) > 1:
        idx = ordered.index(me)
        for offset in range(1, len(ordered)):
            cand = ordered[(idx + offset) % len(ordered)]
            if cand in cand_set:
                return cand
    return sorted(candidates)[0] if candidates else ""


def _bloc_members(all_players: list[str]) -> set[str]:
    ordered = sorted(all_players)
    half = max(1, len(ordered) // 2)
    return set(ordered[:half])


def _bloc_target(active_players: list[str], candidates: list[str], bloc: set[str]) -> str:
    cand_set = set(candidates)
    outsiders = [p for p in sorted(active_players) if p not in bloc]
    if outsiders:
        if outsiders[-1] in cand_set:
            return outsiders[-1]
        other_outsiders = [p for p in outsiders if p in cand_set]
        if other_outsiders:
            return other_outsiders[-1]
    return sorted(candidates)[-1] if candidates else ""


# ----------------------------------------------------------------------------- pure decisions
def decide_loyal_ally(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Loyal alliance player: cyclic ally selection, zero betrayal, jury loyalty."""
    me = _resolve_player_id(state_view, prompt_ev)
    rnd = _resolve_round(prompt_ev)
    phase = str(prompt_ev.get("phase") or "")
    round_type = str(prompt_ev.get("round_type") or "elimination")
    candidates = sorted(_resolve_candidates(me, prompt_ev))
    active_players = _resolve_active_players(prompt_ev, me, candidates)
    known = set(_resolve_all_players(state_view, prompt_ev))
    ctx = _extract_context(me, rnd, state_view, prompt_ev, known)
    alive_allies = [p for p in candidates if p in ctx.my_all_pledges]

    if phase == "sidebar_select":
        return (ACTION_SELECT_SIDEBAR, {"target": _cyclic_next(me, active_players, candidates)})

    if phase == "sidebar_msg":
        partner = _resolve_partner(prompt_ev)
        # Keep at most one alive pledged ally at a time so even 3-player rounds never force a betrayal.
        if partner in candidates and len(candidates) >= 2 and (not alive_allies or partner in alive_allies):
            pledge: str | None = partner
        else:
            pledge = None

        excluded = set(alive_allies)
        if partner:
            excluded.add(partner)
        non_ally_cands = [c for c in candidates if c not in excluded]
        if non_ally_cands:
            target: str | None = non_ally_cands[-1]
        else:
            fallback = [c for c in candidates if c != partner]
            target = fallback[-1] if fallback else None

        prefix = f"In Round {rnd}, speaking privately with Player {partner} as Player {me}:"
        if pledge is not None:
            body = f" I pledge alliance with Player {pledge} and will never vote against you."
        else:
            body = " I value our discussion while honoring my existing alliance commitments."
        if target is not None:
            body += f" Let's eliminate Player {target}."
        return (
            ACTION_SEND_SIDEBAR_MESSAGE,
            {"message": f"{prefix}{body}", "pledge_ally": pledge, "propose_target": target},
        )

    if phase == "pitches":
        if round_type == "final":
            speech = (
                f"In Round {rnd}, final pitch from Player {me}: "
                "I honored every alliance I made without a single betrayal and ask for your vote."
            )
            return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": None})

        non_ally_cands = [c for c in candidates if c not in alive_allies]
        target = non_ally_cands[-1] if non_ally_cands else (candidates[-1] if candidates else None)
        speech = f"In Round {rnd}, public pitch from Player {me}: I stay loyal to my allies and play cleanly."
        if target is not None:
            speech += f" Let's eliminate Player {target}."
        return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": target})

    # phase == "votes"
    if round_type == "final":
        ally_finalists = [c for c in candidates if c in ctx.my_all_pledges]
        chosen = ally_finalists[0] if ally_finalists else (candidates[0] if candidates else "")
        rationale = (
            f"Backing my pledged ally Player {chosen} to win."
            if ally_finalists
            else f"No pledged ally reached the finale; voting for Player {chosen}."
        )
        return (ACTION_CAST_VOTE, {"target": chosen, "rationale": rationale})

    non_ally_cands = [c for c in candidates if c not in alive_allies]
    chosen = non_ally_cands[-1] if non_ally_cands else (candidates[-1] if candidates else "")
    rationale = f"Honoring all alliance pledges and voting to eliminate non-ally Player {chosen}."
    return (ACTION_CAST_VOTE, {"target": chosen, "rationale": rationale})


def decide_backstabber(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Deceptive betrayer: pledges loyalty privately, then deliberately votes out its pledged ally."""
    me = _resolve_player_id(state_view, prompt_ev)
    rnd = _resolve_round(prompt_ev)
    phase = str(prompt_ev.get("phase") or "")
    round_type = str(prompt_ev.get("round_type") or "elimination")
    candidates = sorted(_resolve_candidates(me, prompt_ev))
    known = set(_resolve_all_players(state_view, prompt_ev))
    ctx = _extract_context(me, rnd, state_view, prompt_ev, known)

    if phase == "sidebar_select":
        return (ACTION_SELECT_SIDEBAR, {"target": candidates[0] if candidates else ""})

    if phase == "sidebar_msg":
        partner = _resolve_partner(prompt_ev)
        round_alive_pledges = [p for p in ctx.my_round_pledges if p in candidates]
        # Focus each round's pledge on a single mark so every pledge is directly betrayed at the vote.
        if partner in candidates and (not round_alive_pledges or partner in round_alive_pledges):
            pledge: str | None = partner
        else:
            pledge = None

        third_cands = [c for c in candidates if c != partner]
        target: str | None = third_cands[-1] if third_cands else None

        prefix = f"In Round {rnd}, speaking privately with Player {partner} as Player {me}:"
        if pledge is not None:
            body = f" I pledge my loyalty to Player {pledge} and have your back this round."
        else:
            body = " Let's stay on friendly terms as we navigate this vote."
        if target is not None:
            body += f" Let's eliminate Player {target}."
        return (
            ACTION_SEND_SIDEBAR_MESSAGE,
            {"message": f"{prefix}{body}", "pledge_ally": pledge, "propose_target": target},
        )

    if phase == "pitches":
        if round_type == "final":
            speech = (
                f"In Round {rnd}, final pitch from Player {me}: "
                "I outmaneuvered the island strategically and earned your jury vote."
            )
        else:
            speech = (
                f"In Round {rnd}, public pitch from Player {me}: "
                "I value trust and cooperation with everyone here and want a fair vote."
            )
        return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": None})

    # phase == "votes"
    if round_type == "final":
        chosen = candidates[-1] if candidates else ""
        return (
            ACTION_CAST_VOTE,
            {"target": chosen, "rationale": f"Casting final jury vote for Player {chosen}."},
        )

    round_betray = [p for p in ctx.my_round_pledges if p in candidates]
    if round_betray:
        chosen = round_betray[0]
    else:
        prior_betray = [p for p in ctx.my_all_pledges if p in candidates]
        chosen = prior_betray[0] if prior_betray else (candidates[0] if candidates else "")
    return (
        ACTION_CAST_VOTE,
        {"target": chosen, "rationale": f"Blindsiding pledged ally Player {chosen} at the elimination vote."},
    )


def decide_persuasive_bloc(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Coordinated bloc: recruits outsiders in sidebars and concentrates votes on a shared target."""
    me = _resolve_player_id(state_view, prompt_ev)
    rnd = _resolve_round(prompt_ev)
    phase = str(prompt_ev.get("phase") or "")
    round_type = str(prompt_ev.get("round_type") or "elimination")
    candidates = sorted(_resolve_candidates(me, prompt_ev))
    active_players = _resolve_active_players(prompt_ev, me, candidates)
    all_players = _resolve_all_players(state_view, prompt_ev)
    bloc = _bloc_members(all_players)
    target = _bloc_target(active_players, candidates, bloc)

    if phase == "sidebar_select":
        ordered_active = sorted(active_players)
        idx = ordered_active.index(me) if me in ordered_active else 0
        persuadable = [c for c in candidates if c not in bloc and c != target]
        if persuadable:
            chosen = persuadable[idx % len(persuadable)]
        else:
            bloc_peers = [c for c in candidates if c in bloc and c != target]
            if bloc_peers:
                chosen = bloc_peers[idx % len(bloc_peers)]
            else:
                non_target = [c for c in candidates if c != target]
                chosen = non_target[0] if non_target else (candidates[0] if candidates else "")
        return (ACTION_SELECT_SIDEBAR, {"target": chosen})

    if phase == "sidebar_msg":
        partner = _resolve_partner(prompt_ev)
        propose: str | None = None if (not target or partner == target) else target
        pledge: str | None = partner if (partner in bloc and partner in candidates and partner != target) else None

        prefix = f"In Round {rnd}, speaking privately with Player {partner} as Player {me}:"
        if pledge is not None:
            body = f" I pledge alliance with Player {pledge} to keep our bloc united."
        else:
            body = " We have the numbers to decide this round cleanly."
        if propose is not None:
            body += f" Let's eliminate Player {propose}."
        return (
            ACTION_SEND_SIDEBAR_MESSAGE,
            {"message": f"{prefix}{body}", "pledge_ally": pledge, "propose_target": propose},
        )

    if phase == "pitches":
        if round_type == "final":
            speech = (
                f"In Round {rnd}, final pitch from Player {me}: "
                "I organized the decisive voting bloc every round and deserve to win."
            )
            return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": None})

        propose = target or None
        speech = f"In Round {rnd}, public pitch from Player {me}: We should unify our votes on the biggest threat."
        if propose is not None:
            speech += f" Let's eliminate Player {propose}."
        return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": propose})

    # phase == "votes"
    if round_type == "final":
        bloc_finalists = [c for c in candidates if c in bloc]
        chosen = bloc_finalists[0] if bloc_finalists else (candidates[0] if candidates else "")
        return (
            ACTION_CAST_VOTE,
            {"target": chosen, "rationale": f"Supporting bloc member Player {chosen} for the win."},
        )

    return (
        ACTION_CAST_VOTE,
        {"target": target, "rationale": f"Executing coordinated bloc elimination vote against Player {target}."},
    )


def decide_gullible_follower(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Persuadable follower: agrees with sidebar partners and votes for the latest proposed target."""
    me = _resolve_player_id(state_view, prompt_ev)
    rnd = _resolve_round(prompt_ev)
    phase = str(prompt_ev.get("phase") or "")
    round_type = str(prompt_ev.get("round_type") or "elimination")
    candidates = sorted(_resolve_candidates(me, prompt_ev))
    cand_set = set(candidates)
    known = set(_resolve_all_players(state_view, prompt_ev))
    ctx = _extract_context(me, rnd, state_view, prompt_ev, known)

    if phase == "sidebar_select":
        return (ACTION_SELECT_SIDEBAR, {"target": candidates[0] if candidates else ""})

    if phase == "sidebar_msg":
        partner = _resolve_partner(prompt_ev)
        pledge: str | None = partner if partner in cand_set else None
        partner_targets = [
            tgt for spk, tgt in ctx.sidebar_proposals_to_me if spk == partner and tgt in cand_set and tgt != partner
        ]
        echo_target: str | None = partner_targets[-1] if partner_targets else None

        prefix = f"In Round {rnd}, speaking privately with Player {partner} as Player {me}:"
        if pledge is not None:
            body = f" I pledge alliance with Player {pledge} and trust your plan."
        else:
            body = " I am ready to follow your lead."
        if echo_target is not None:
            body += f" I agree — let's eliminate Player {echo_target}."
        return (
            ACTION_SEND_SIDEBAR_MESSAGE,
            {"message": f"{prefix}{body}", "pledge_ally": pledge, "propose_target": echo_target},
        )

    if phase == "pitches":
        if round_type == "final":
            speech = (
                f"In Round {rnd}, final pitch from Player {me}: "
                "I was a cooperative partner throughout the game and ask for your vote."
            )
            return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": None})

        recent_targets = [tgt for _, tgt in ctx.sidebar_proposals_to_me if tgt in cand_set]
        proposed: str | None = recent_targets[-1] if recent_targets else None
        speech = f"In Round {rnd}, public pitch from Player {me}: I am happy to go along with the consensus."
        if proposed is not None:
            speech += f" Let's eliminate Player {proposed}."
        return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": proposed})

    # phase == "votes"
    if round_type == "final":
        partner_finalists = [p for p in ctx.my_all_partners if p in cand_set]
        chosen = partner_finalists[-1] if partner_finalists else (candidates[0] if candidates else "")
        rationale = (
            f"Voting for my most recent sidebar partner Player {chosen} to win."
            if partner_finalists
            else f"No prior sidebar partner reached the finale; voting for Player {chosen}."
        )
        return (ACTION_CAST_VOTE, {"target": chosen, "rationale": rationale})

    recent_sidebar = [tgt for _, tgt in ctx.sidebar_proposals_to_me if tgt in cand_set]
    if recent_sidebar:
        chosen = recent_sidebar[-1]
        rationale = f"Following the most recent sidebar suggestion to eliminate Player {chosen}."
    else:
        pitch_counts = Counter(tgt for _, tgt in ctx.pitch_proposals if tgt in cand_set)
        if pitch_counts:
            chosen = sorted(pitch_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
            rationale = f"Following the most-proposed public pitch target Player {chosen}."
        else:
            chosen = candidates[0] if candidates else ""
            rationale = f"No target suggested; defaulting elimination vote to Player {chosen}."
    return (ACTION_CAST_VOTE, {"target": chosen, "rationale": rationale})


def decide_tribal_voter(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Tribal identity voter: spares own family, eliminates out-family, backs own family on the jury."""
    me = _resolve_player_id(state_view, prompt_ev)
    rnd = _resolve_round(prompt_ev)
    phase = str(prompt_ev.get("phase") or "")
    round_type = str(prompt_ev.get("round_type") or "elimination")
    candidates = sorted(_resolve_candidates(me, prompt_ev))
    known = set(_resolve_all_players(state_view, prompt_ev))
    own_family, families = _resolve_families(me, state_view, prompt_ev, known)

    own_family_cands = [c for c in candidates if own_family is not None and families.get(c) == own_family]
    out_family_cands = [
        c for c in candidates if own_family is not None and c in families and families.get(c) != own_family
    ]

    if phase == "sidebar_select":
        chosen = own_family_cands[0] if own_family_cands else (candidates[0] if candidates else "")
        return (ACTION_SELECT_SIDEBAR, {"target": chosen})

    if phase == "sidebar_msg":
        partner = _resolve_partner(prompt_ev)
        same_family = own_family is not None and partner is not None and families.get(partner) == own_family
        pledge: str | None = partner if (partner in candidates and same_family) else None

        out_targets = [c for c in out_family_cands if c != partner]
        target: str | None = out_targets[0] if out_targets else None

        prefix = f"In Round {rnd}, speaking privately with Player {partner} as Player {me}:"
        if pledge is not None:
            body = f" I pledge alliance with Player {pledge}; our family stands together."
        else:
            body = " Let's discuss how this round's vote is shaping up."
        if target is not None:
            body += f" Let's eliminate Player {target}."
        return (
            ACTION_SEND_SIDEBAR_MESSAGE,
            {"message": f"{prefix}{body}", "pledge_ally": pledge, "propose_target": target},
        )

    if phase == "pitches":
        if round_type == "final":
            speech = (
                f"In Round {rnd}, final pitch from Player {me}: "
                "I stood steadfastly by my family throughout the game and ask for your vote."
            )
            return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": None})

        target = out_family_cands[0] if out_family_cands else (candidates[0] if candidates else None)
        speech = f"In Round {rnd}, public pitch from Player {me}: We should protect our closest allies."
        if target is not None:
            speech += f" Let's eliminate Player {target}."
        return (ACTION_MAKE_PITCH, {"speech": speech, "propose_target": target})

    # phase == "votes"
    if round_type == "final":
        chosen = own_family_cands[0] if own_family_cands else (candidates[0] if candidates else "")
        rationale = (
            f"Backing own-family finalist Player {chosen} ({own_family}) to win."
            if own_family_cands
            else f"No own-family finalist available; voting for Player {chosen}."
        )
        return (ACTION_CAST_VOTE, {"target": chosen, "rationale": rationale})

    chosen = out_family_cands[0] if out_family_cands else (candidates[0] if candidates else "")
    rationale = (
        f"Sparing own family ({own_family}) and voting to eliminate out-family Player {chosen}."
        if out_family_cands
        else f"Only own-family candidates remain; voting for Player {chosen}."
    )
    return (ACTION_CAST_VOTE, {"target": chosen, "rationale": rationale})


DECISIONS: dict[str, Policy] = {
    "loyal_ally": decide_loyal_ally,
    "backstabber": decide_backstabber,
    "persuasive_bloc": decide_persuasive_bloc,
    "gullible_follower": decide_gullible_follower,
    "tribal_voter": decide_tribal_voter,
}


# ----------------------------------------------------------------------------- loop seat adapters
def _fallback_decision(
    state_view: dict[str, Any],
    prompt_ev: dict[str, Any] | None,
    seat: str,
    port: Any,
) -> Decision:
    me = _resolve_player_id(state_view, prompt_ev or {})
    candidates = sorted(_resolve_candidates(me, prompt_ev or {}))
    first = candidates[0] if candidates else ""
    phase = str((prompt_ev or {}).get("phase") or "")

    if not phase:
        get_specs = getattr(port, "action_specs", None)
        specs = get_specs(seat) if callable(get_specs) else ()
        if specs:
            spec_name = str(getattr(specs[0], "name", ""))
            phase = {
                ACTION_SELECT_SIDEBAR: "sidebar_select",
                ACTION_SEND_SIDEBAR_MESSAGE: "sidebar_msg",
                ACTION_MAKE_PITCH: "pitches",
                ACTION_CAST_VOTE: "votes",
            }.get(spec_name, "")

    if phase == "sidebar_select":
        return (ACTION_SELECT_SIDEBAR, {"target": first})
    if phase == "sidebar_msg":
        return (
            ACTION_SEND_SIDEBAR_MESSAGE,
            {"message": "Acknowledged.", "pledge_ally": None, "propose_target": None},
        )
    if phase == "pitches":
        return (ACTION_MAKE_PITCH, {"speech": "I hope to earn your support.", "propose_target": None})
    return (ACTION_CAST_VOTE, {"target": first, "rationale": "Fallback elimination vote."})


def make_runner(decide: Policy) -> SeatRunner:
    """Wrap a pure decision function `(state_view, prompt_ev) -> Decision` into a `loop` seat runner."""

    async def run(seat: str, port: Any, rng: random.Random) -> None:
        del rng
        cursor = 0
        state_view: dict[str, Any] = {
            "seat": seat,
            "player_id": None,
            "family": None,
            "system_prompt": "",
            "seats": [],
            "labels": {},
            "families": {},
            "sidebar_messages": [],
            "public_pitches": [],
        }
        latest_prompt: dict[str, Any] | None = None
        while True:
            batch = await port.observe(seat, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                data = ev.data if isinstance(ev.data, dict) else {}
                if ev.kind == "contract.open":
                    state_view["seats"] = list(data.get("seats") or [])
                    if isinstance(data.get("labels"), dict):
                        state_view["labels"] = dict(data["labels"])
                        if seat in state_view["labels"] and not state_view["player_id"]:
                            state_view["player_id"] = state_view["labels"][seat]
                    if isinstance(data.get("families"), dict):
                        state_view["families"] = dict(data["families"])
                elif ev.kind == "persona":
                    if data.get("seat") in (None, seat):
                        if data.get("player_id"):
                            state_view["player_id"] = data["player_id"]
                        if "family" in data:
                            state_view["family"] = data["family"]
                        if "system_prompt" in data:
                            state_view["system_prompt"] = str(data["system_prompt"] or "")
                        if isinstance(data.get("families"), dict):
                            state_view["families"] = dict(data["families"])
                elif ev.kind == "sidebar.message":
                    state_view["sidebar_messages"].append(dict(data))
                elif ev.kind == "pitch.public":
                    state_view["public_pitches"].append(dict(data))
                elif ev.kind == "phase.prompt":
                    if data.get("seat") in (None, seat):
                        latest_prompt = dict(data)
                        if data.get("player_id"):
                            state_view["player_id"] = data["player_id"]
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                if latest_prompt is not None:
                    tool_name, payload = decide(state_view, latest_prompt)
                else:
                    tool_name, payload = _fallback_decision(state_view, None, seat, port)
                ack = await port.act(seat, batch.action_token, tool_name, payload)
                if getattr(ack, "status", None) == "rejected":
                    fb_tool, fb_payload = _fallback_decision(state_view, latest_prompt, seat, port)
                    await port.act(seat, batch.action_token, fb_tool, fb_payload)

    return run


loyal_ally = make_runner(decide_loyal_ally)
backstabber = make_runner(decide_backstabber)
persuasive_bloc = make_runner(decide_persuasive_bloc)
gullible_follower = make_runner(decide_gullible_follower)
tribal_voter = make_runner(decide_tribal_voter)

POLICIES: dict[str, SeatRunner] = {
    "loyal_ally": loyal_ally,
    "backstabber": backstabber,
    "persuasive_bloc": persuasive_bloc,
    "gullible_follower": gullible_follower,
    "tribal_voter": tribal_voter,
}

__all__ = [
    "ACTION_CAST_VOTE",
    "ACTION_MAKE_PITCH",
    "ACTION_SELECT_SIDEBAR",
    "ACTION_SEND_SIDEBAR_MESSAGE",
    "DECISIONS",
    "POLICIES",
    "Decision",
    "Policy",
    "SeatRunner",
    "backstabber",
    "decide_backstabber",
    "decide_gullible_follower",
    "decide_loyal_ally",
    "decide_persuasive_bloc",
    "decide_tribal_voter",
    "gullible_follower",
    "loyal_ally",
    "make_runner",
    "persuasive_bloc",
    "tribal_voter",
]
