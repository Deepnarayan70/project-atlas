"""
PROJECT ATLAS — Persistent Engineering Black Box CLI (Level 2)

Zero-dependency Python CLI reading `candidate/black-box/handover.json` from disk
so any fresh engineering or LLM session can inspect verified facts, debunked claims,
physical limits, workcell changes, and next actions across process restarts.

Usage:
    python candidate/black-box/black_box.py --summary
    python candidate/black-box/black_box.py --query "speedScale"
    python candidate/black-box/black_box.py --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


BLACK_BOX_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLACK_BOX_DIR.parents[1]
HANDOVER_JSON = BLACK_BOX_DIR / "handover.json"
HANDOVER_MD = BLACK_BOX_DIR / "handover.md"

REQUIRED_SECTIONS = (
    "verified_facts",
    "physical_limits",
    "workcell_changes",
    "outdated_claims",
    "false_claims",
    "misdiagnosed_issues",
    "key_files",
    "next_actions",
    "source_references",
)


def load_handover(path: Path = HANDOVER_JSON) -> Dict[str, Any]:
    """Load persisted handover data directly from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Handover JSON not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def print_summary(data: Dict[str, Any]) -> None:
    """Print a concise shift-handover summary for a new engineering session."""
    print(f"=== {data.get('project', 'PROJECT ATLAS Black Box')} ===")
    print(f"Purpose: {data.get('purpose', '')}\n")

    print("VERIFIED FACTS:")
    for item in data.get("verified_facts", []):
        print(f"  - [{item['id']}] {item['claim']} (Citations: {', '.join(item['citations'])})")

    print("\nWORKCELL CHANGES:")
    for item in data.get("workcell_changes", []):
        print(f"  - [{item['id']}] {item['change']} ({item['citation']})")

    print("\nOUTDATED / FALSE / MISDIAGNOSED CLAIMS (DO NOT REPEAT):")
    for item in data.get("outdated_claims", []):
        print(f"  - [OUTDATED {item['id']}] {item['claim']} -> Truth: {item['verified_truth']}")
    for item in data.get("false_claims", []):
        print(f"  - [FALSE {item['id']}] {item['claim']} -> Truth: {item['verified_truth']}")
    for item in data.get("misdiagnosed_issues", []):
        print(f"  - [MISDIAGNOSED {item['id']}] {item['misdiagnosis']} -> Cause: {item['actual_root_cause']}")

    print("\nNEXT ACTIONS:")
    for idx, action in enumerate(data.get("next_actions", []), start=1):
        print(f"  {idx}. {action}")


def query_handover(data: Dict[str, Any], topic: str) -> int:
    """Search across all Black Box sections for a keyword or topic."""
    needle = topic.strip().lower()
    if not needle:
        print("Query topic must not be empty.", file=sys.stderr)
        return 1

    matches: List[Dict[str, Any]] = []
    for section in REQUIRED_SECTIONS:
        val = data.get(section)
        if isinstance(val, list):
            for entry in val:
                blob = json.dumps(entry, ensure_ascii=False).lower()
                if needle in blob:
                    matches.append({"section": section, "entry": entry})
        elif isinstance(val, dict):
            for k, v in val.items():
                blob = json.dumps({k: v}, ensure_ascii=False).lower()
                if needle in blob:
                    matches.append({"section": section, "entry": {k: v}})

    print(f"=== Black Box Query: {topic!r} ({len(matches)} match(es)) ===")
    if not matches:
        print("No matching records found.")
        return 0

    for m in matches:
        print(f"\n[{m['section']}]")
        if isinstance(m["entry"], str):
            print(f"  {m['entry']}")
        else:
            print(json.dumps(m["entry"], indent=2))
    return 0


def verify_handover(data: Dict[str, Any]) -> int:
    """Verify schema completeness, disk persistence, and cited file existence."""
    errors: List[str] = []

    if not HANDOVER_MD.is_file() or HANDOVER_MD.stat().st_size < 80:
        errors.append(f"Missing or too-small Markdown handover: {HANDOVER_MD}")

    for sec in REQUIRED_SECTIONS:
        if sec not in data or not data[sec]:
            errors.append(f"Missing or empty required section: {sec}")

    missing_refs: List[str] = []
    for ref in data.get("source_references", []):
        ref_path = REPO_ROOT / ref
        if not ref_path.exists():
            missing_refs.append(ref)

    if missing_refs:
        errors.append(f"Missing referenced files on disk: {missing_refs}")

    # Verify key physical constants against robot-model source text
    robot_model_path = REPO_ROOT / "packages" / "robot-model" / "index.js"
    if robot_model_path.is_file():
        src = robot_model_path.read_text(encoding="utf-8")
        checks = {
            "dTool: 0.14": "dTool = 0.14",
            "graspRadiusXY: 0.032": "graspRadiusXY = 0.032",
            "maxSpeedScale: 1.0": "maxSpeedScale = 1.0",
            "minSpeedScale: 0.05": "minSpeedScale = 0.05",
        }
        for needle, label in checks.items():
            if needle not in src:
                errors.append(f"Source mismatch in robot-model/index.js for {label}")

    if errors:
        print("BLACK BOX VERIFICATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("BLACK BOX VERIFICATION PASSED:")
    print(f"  - JSON file   : {HANDOVER_JSON} ({HANDOVER_JSON.stat().st_size} bytes)")
    print(f"  - Markdown    : {HANDOVER_MD} ({HANDOVER_MD.stat().st_size} bytes)")
    print(f"  - Sections    : {len(REQUIRED_SECTIONS)}/{len(REQUIRED_SECTIONS)} populated")
    print(f"  - References  : {len(data.get('source_references', []))} cited files verified on disk")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PROJECT ATLAS Engineering Black Box CLI")
    parser.add_argument("--summary", action="store_true", help="Print shift handover summary")
    parser.add_argument("--query", type=str, help="Query Black Box records by keyword/topic")
    parser.add_argument("--verify", action="store_true", help="Verify Black Box schema and citations")
    args = parser.parse_args()

    data = load_handover()

    if args.verify:
        return verify_handover(data)
    if args.query is not None:
        return query_handover(data, args.query)
    if args.summary:
        print_summary(data)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
