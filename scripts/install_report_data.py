"""Install the approved report archive without overwriting other runs."""
import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "8ae14a9677b7e8cae16a2b6f5836cb7d390bb951dd7eee0de2d4426dcec0f66e"
FILES = {
    f"results/final/{target}/{name}.csv"
    for target in ("WL", "HL", "EL", "TL")
    for name in ("test_ids", "test_predictions")
} | {
    f"results/baselines_final/{name}"
    for name in ("comparison.csv", "paired_comparison.csv", "test_predictions.csv",
                 "baseline_configs.json")
}


def install(archive, root):
    root = root.resolve()
    pending = {}
    with archive.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != SHA256:
            raise SystemExit("Unexpected archive SHA-256. Request the matching report archive.")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as tar:
            for name in sorted(FILES):
                dst = root / name
                if not dst.resolve().is_relative_to(root) or dst.is_symlink():
                    raise SystemExit(f"Unsafe destination: {dst}")
                data = tar.extractfile(name).read()
                if not dst.exists():
                    pending[dst] = data
                elif dst.read_bytes() != data:
                    raise SystemExit(f"Different file already exists: {dst}. Use a clean clone.")
    for dst, data in pending.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as out:
            out.write(data)
    print(f"Verified {len(FILES)} report files, installed {len(pending)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    install(parser.parse_args().archive, ROOT)
