"""Verify the published artifact or run its small exhaustive checks."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "tpds_major_revision_20261202"
INC = ROOT / "incremental"


def read(path):
    return json.loads(path.read_bytes())


def verify_hash(path, expected):
    if os.name == "nt":
        path = Path("\\\\?\\" + os.path.abspath(path))
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify():
    """Check the frozen protocols, all required inputs, and exact references."""
    for plan_path, records in (
        (BASE / "protocol_revision.json", BASE / "experiments"),
        (INC / "protocol.json", INC / "records"),
    ):
        plan = read(plan_path)
        for filename, expected in plan["sources"].items():
            verify_hash(plan_path.parent / filename, expected)
        for filename, expected in plan["queries"].items():
            verify_hash(records / filename, expected)
        for dataset in plan["datasets"].values():
            verify_hash(records / dataset["path"], dataset["sha"])
        print(f"{plan_path.name}: {len(plan['datasets'])} datasets, "
              f"{len(plan['queries'])} query files, {len(plan['jobs'])} planned jobs")

    verify_hash(BASE / "protocol_revision.json", plan["baseline_protocol"])
    summary = read(BASE / "experiments" / "summary_revision.json")
    for filename, expected in summary["reference_source_hashes"].items():
        verify_hash(ROOT / filename, expected)
    supplement = read(ROOT / "results" / "analysis.json")
    for label, expected in supplement["reference_hashes"].items():
        verify_hash(BASE / "experiments" / f"order_{label}_window_32_0.json.gz", expected)
    print("Frozen sources, inputs, queries, and exact-reference files verified.")


def configure_bench():
    if sys.platform != "linux":
        raise SystemExit("The frozen benchmark runner requires Linux. File verification works on any platform.")
    os.environ["TPDS_BASE"] = str(BASE)
    sys.path.insert(0, str(INC))


def smoke():
    configure_bench()
    if len(os.sched_getaffinity(0)) < 4:
        raise SystemExit("The exhaustive smoke test requires four available logical CPUs.")
    from check_structure import schedule_audit

    report = schedule_audit()
    print(json.dumps(report, indent=2))
    print("All exhaustive schedule checks passed.")


def audit():
    configure_bench()
    for directory, pattern in ((BASE / "experiments", "legacy_*.json.gz"),
                               (INC / "records", "replay_*.json.gz")):
        if not any(directory.glob(pattern)):
            raise SystemExit("Extract both record-release ZIPs into the repository root before running the audit.")
    from analyze_increment import main as analyze
    from summarize_revision import summarize

    summarize()
    analyze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "smoke", "audit"))
    command = parser.parse_args().command
    {"verify": verify, "smoke": smoke, "audit": audit}[command]()
