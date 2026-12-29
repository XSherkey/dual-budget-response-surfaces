"""Verify the release or recompute all nine tables without timing a new run."""
import argparse
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import cloud_common as c

REF = ROOT / "reference"


def verify():
    c.verify_bundle()
    manifest = c.read(REF / "manifest.json")
    for name, digest in manifest["files"].items():
        if c.sha(REF / name) != digest:
            raise ValueError(f"Reference checksum mismatch for {name}")
    stamp = c.read(REF / "identity.json")
    audit = c.read(REF / "audit.json")
    assert stamp["bundle"] == manifest["recorded_bundle_sha256"]
    assert stamp["tag"] == manifest["original_identity"] == audit["identity"]
    assert not stamp["smoke"] and not audit["smoke"]
    assert audit["shards"] == len(list(c.matrix())) == 1380
    assert audit["mismatches"] == audit["violations"] == 0
    print("Verified public sources, inputs, reference files and original run identity.")
    return manifest, stamp


def replay(archive, manifest, stamp):
    if c.sha(archive) != manifest["sha256"]:
        raise ValueError("Expected the v2.0.0 public records archive. Check its SHA-256.")
    from summarize_cloud_v4 import reduce_shards, TABLES

    expected = {"runs/" + j["key"] + ".json" for j in c.matrix()}
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "runs").mkdir()
        with tarfile.open(archive, "r|gz") as records:
            for member in records:
                if not member.isfile() or member.name not in expected:
                    raise ValueError(f"Unexpected archive entry {member.name}")
                expected.remove(member.name)
                with records.extractfile(member) as f, (out / member.name).open("xb") as dst:
                    shutil.copyfileobj(f, dst)
        if expected:
            raise ValueError(f"Missing {len(expected)} records")
        reduce_shards(out, stamp, smoke=False)
        if c.read(out / "audit.json") != c.read(REF / "audit.json"):
            raise ValueError("Audit totals differ")
        for table in TABLES:
            name = table + ".csv"
            if c.sha(out / name) != manifest["files"][name]:
                raise ValueError(f"Regenerated table differs from reference: {name}")
            print("Matched", name)
        print("Recomputed all nine tables from 1,380 records and matched the audit totals.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Path to the v2.0.0 .tar.gz release asset")
    args = parser.parse_args()
    manifest, stamp = verify()
    if args.records:
        replay(args.records, manifest, stamp)
