#!/usr/bin/env python3
"""Validate and schedule the G7 Lily Pad roadmap backlog.

The roadmap cards carry ``pad`` and ``depends_on`` fields. This consumer
derives a legal schedule from that dependency graph instead of trusting the
authored order: it checks pad coverage, topological dependency order, and
concrete numeric gates, then returns the next ready card for a set of done ids.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAD_RE = re.compile(r"^L([0-8])$")


def load_plan(cards_path: Path, priority_path: Path):
    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    backlog = json.loads(priority_path.read_text(encoding="utf-8"))
    return cards, backlog


def validate_plan(cards, backlog):
    errors = []
    if backlog.get("schema") != "wubu.backlog_priority/1":
        errors.append("priority schema must be wubu.backlog_priority/1")
    if backlog.get("source") != "research/math_cards_roadmap.json":
        errors.append("priority source must be research/math_cards_roadmap.json")

    cards_by_id = {}
    for card in cards:
        cid = card.get("id")
        if not cid:
            errors.append("card missing id")
            continue
        if cid in cards_by_id:
            errors.append(f"duplicate card id {cid}")
        cards_by_id[cid] = card

    priority = backlog.get("priority")
    if not isinstance(priority, list) or not priority:
        return errors + ["priority must be a non-empty list"]

    priority_set = set(priority)
    card_set = set(cards_by_id)
    missing_cards = sorted(priority_set - card_set)
    missing_priority = sorted(card_set - priority_set)
    if missing_cards:
        errors.append(f"priority references unknown cards: {', '.join(missing_cards)}")
    if missing_priority:
        errors.append(f"priority is missing cards: {', '.join(missing_priority)}")
    if len(priority) != len(priority_set):
        errors.append("priority contains duplicate ids")

    covered_pads = set()
    pad_has_lower_dep = {}
    seen = set()
    last_pad = -1
    for cid in priority:
        card = cards_by_id.get(cid)
        if card is None:
            continue
        pad_match = PAD_RE.match(str(card.get("pad", "")))
        if not pad_match:
            errors.append(f"{cid} has invalid pad {card.get('pad')!r}")
            continue
        pad = int(pad_match.group(1))
        covered_pads.add(pad)
        if pad < last_pad:
            errors.append(f"priority goes backwards on pads at {cid} (L{pad} after L{last_pad})")
        last_pad = max(last_pad, pad)

        deps = card.get("depends_on")
        if not isinstance(deps, list):
            errors.append(f"{cid} depends_on must be a list")
            deps = []
        for dep in deps:
            if dep not in cards_by_id:
                errors.append(f"{cid} depends on unknown card {dep}")
            elif dep not in seen:
                errors.append(f"{cid} dependency {dep} appears later in priority")
        lower = [
            dep for dep in deps
            if dep in cards_by_id
            and PAD_RE.match(str(cards_by_id[dep].get("pad", "")))
            and int(PAD_RE.match(str(cards_by_id[dep]["pad"])).group(1)) < pad
        ]
        if lower:
            pad_has_lower_dep[pad] = True
        seen.add(cid)

    for pad in sorted(covered_pads):
        if pad > 0 and not pad_has_lower_dep.get(pad):
            errors.append(f"L{pad} cards have no dependency on a lower pad")

    deferred = backlog.get("deferred_pads", {})
    if not isinstance(deferred, dict):
        errors.append("deferred_pads must be an object")
        deferred = {}
    for pad in range(9):
        if pad not in covered_pads and f"L{pad}" not in deferred:
            errors.append(f"L{pad} has no card and is not declared in deferred_pads")
    for label, reason in deferred.items():
        if not str(reason).strip():
            errors.append(f"deferred pad {label} has no reason")

    for cid, card in cards_by_id.items():
        threshold = str(card.get("win_threshold", ""))
        if not re.search(r"\d", threshold):
            errors.append(f"{cid} win_threshold has no numeric gate")
    return errors


def next_ready(cards, backlog, done):
    cards_by_id = {card["id"]: card for card in cards}
    for cid in backlog["priority"]:
        if cid in done:
            continue
        deps = cards_by_id[cid].get("depends_on", [])
        if all(dep in done for dep in deps):
            return cid
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", default=str(ROOT / "research" / "math_cards_roadmap.json"))
    parser.add_argument("--priority", default=str(ROOT / "research" / "backlog_priority.json"))
    parser.add_argument("--validate", action="store_true", help="validate the plan (default)")
    parser.add_argument("--next", action="store_true", help="print the next ready card id")
    parser.add_argument("--done", action="append", default=[], help="completed card ids (comma separated)")
    args = parser.parse_args(argv)

    cards, backlog = load_plan(Path(args.cards), Path(args.priority))
    errors = validate_plan(cards, backlog)
    if errors:
        for error in errors:
            print(f"INVALID: {error}", file=sys.stderr)
        return 1

    if args.next:
        done = set()
        for item in args.done:
            done.update(part.strip() for part in item.split(",") if part.strip())
        cid = next_ready(cards, backlog, done)
        if cid is None:
            print("NO READY CARD", file=sys.stderr)
            return 1
        print(cid)
        return 0

    print(f"valid: {len(cards)} cards, pads L0-L8 covered or deferred")
    return 0


if __name__ == "__main__":
    sys.exit(main())
