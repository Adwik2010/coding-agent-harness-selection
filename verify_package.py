"""Check the Git checkout or compare rebuilt results to the original archive."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_hashes(results_only):
    release = json.loads((ROOT / "integrity.json").read_text(encoding="utf8"))
    updates = json.loads((ROOT / "repository.json").read_text(encoding="utf8"))
    if digest(ROOT / "integrity.json") != updates["integrity.json"]:
        raise ValueError("The replication archive manifest has changed")
    for name in updates.keys() & release.keys():
        if not name.endswith(".py"):
            raise ValueError(f"Cannot override an archived research file: {name}")
    if results_only:
        return {
            name: expected
            for name, expected in release.items()
            if name.endswith(".csv")
            or name == "extension/Pair-explorer.html"
            or (name.endswith((".pdf", ".png")) and name != "extension/paper/paper.pdf")
        }
    return release | updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        action="store_true",
        help="Compare CSVs, plots and the offline explorer to the original replication archive",
    )
    args = parser.parse_args()
    manifest = expected_hashes(args.results)
    changed = [
        name
        for name, expected in manifest.items()
        if not (ROOT / name).is_file() or digest(ROOT / name) != expected
    ]
    if changed:
        raise SystemExit("Missing or changed files\n" + "\n".join(changed))
    print(f"Checked {len(manifest)} SHA-256 digests.")


if __name__ == "__main__":
    main()
