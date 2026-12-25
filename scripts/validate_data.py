"""Executable CLI to validate all bundled Codveda datasets and tracked results."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.studio_helpers import DATASET_REGISTRY, load_registered_dataset, load_tracked_results  # noqa: E402


def main() -> int:
    failed = 0
    for label in DATASET_REGISTRY:
        try:
            df, report = load_registered_dataset(REPO_ROOT, label)
            print(f"[PASS] {label}: rows={report.rows}, cols={report.cols}, nulls={sum(report.null_counts.values())}, dups={report.duplicate_rows}")
        except Exception as exc:
            print(f"[FAIL] {label}: {exc}", file=sys.stderr)
            failed += 1
    try:
        tracked = load_tracked_results(REPO_ROOT)
        print(f"[PASS] results/results_summary.json loaded ({len(tracked)} top-level keys)")
    except Exception as exc:
        print(f"[FAIL] results_summary.json: {exc}", file=sys.stderr)
        failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
