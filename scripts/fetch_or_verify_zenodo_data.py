"""Verify an extracted FinVouch data archive and optionally link its data directory."""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def verify(root):
    expected = json.loads((REPO / "data_manifest_sha256.json").read_bytes())
    paths = list(root.rglob("*"))
    for path in paths:
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unexpected entry: {path.relative_to(root)}")
    present = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    missing = expected.keys() - present
    extra = present - expected.keys()
    if missing or extra:
        raise ValueError(f"Incorrect archive root or file set. Missing: {sorted(missing)[:3]}. "
                         f"Unexpected: {sorted(extra)[:3]}. Select the directory containing SHA256SUMS.txt.")
    for name, value in expected.items():
        with (root / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != value:
            raise ValueError(f"SHA-256 mismatch: {name}")
    print(f"Verified SHA-256 for all {len(expected)} archive files.")


def mount(source):
    link = REPO / "data"
    if link.is_symlink() and link.resolve() == source:
        print("The verified data directory is already linked.")
        return
    if link.is_symlink() or link.exists():
        raise ValueError("An existing data path points elsewhere. Nothing was changed.")
    link.symlink_to(source, target_is_directory=True)
    print(f"Linked data/ to {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="extracted directory containing SHA256SUMS.txt")
    parser.add_argument("--mount", action="store_true", help="link data/ after all checks pass")
    args = parser.parse_args()
    try:
        root = args.directory.expanduser().resolve(strict=True)
        verify(root)
        if args.mount:
            mount(root / "data")
    except (ValueError, OSError) as error:
        parser.error(str(error))
