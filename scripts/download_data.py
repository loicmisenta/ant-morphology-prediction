"""Install the pinned Zenodo dataset locally or on Izar scratch."""

import argparse
import getpass
import hashlib
import os
import shutil
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
RECORD = "25230509"
LINK_RECORDS = {RECORD, "25185864"}
BASE = f"https://zenodo.org/records/{RECORD}"
SHA256 = {
    "artifacts": "ff025aba29a724187010d285db081818f24b1823cec2aee9f22ee6c3c9a2ac29",
    "models": "b9ae0cc339e9cf080d6572f394a667ad40a3160aa4df198621a96bd4a17ae299",
    "raw": "70ce8883afd3a4162c478e5f5081035cf54229da9a2e92002038c89ae47746f1",
    "processed": "27164981bde0ebc6516142bcef39c7bc7d67f484fce56cb1ffb3ef41fc4e919a",
}
TARGETS = {
    "models": Path("trained_models"),
    "raw": Path("Morphology"),
    "processed": Path("processed/unified_protocol"),
    "artifacts": Path("experiment_artifacts"),
}
ARTIFACTS = "ant_experiment_artifacts.zip"


@lru_cache(maxsize=1)
def latest_record():
    """Resolve the public version metadata without sending the private token."""
    import requests

    try:
        response = requests.get(
            f"https://zenodo.org/api/records/{RECORD}/versions/latest", timeout=(15, 30)
        )
        response.raise_for_status()
        metadata = response.json()
        number = str(metadata["id"])
        if str(metadata["conceptrecid"]) != "25185863" or not number.isdecimal():
            raise ValueError
        return number
    except (requests.RequestException, ValueError, KeyError, TypeError):
        raise ValueError("Cannot resolve the Zenodo version. Retry or use --archives DIR.") from None


def share_token():
    from dotenv import dotenv_values

    key = "ZENODO_SHARE_LINK"
    link = os.getenv(key) or dotenv_values(
        ROOT / ".env", interpolate=False, encoding="utf-8-sig"
    ).get(key)
    if not link:
        raise ValueError("Set ZENODO_SHARE_LINK in .env or use --archives DIR.")
    url = urlsplit(link.strip())
    tokens = parse_qs(url.query).get("token", [])
    if (
        url.scheme != "https"
        or url.netloc != "zenodo.org"
        or not url.path.startswith(("/record/", "/records/"))
        or not url.path.rstrip("/").split("/")[-1].isdecimal()
        or url.path.rstrip("/").count("/") != 2
        or len(tokens) != 1
        or not tokens[0].strip()
    ):
        raise ValueError(
            f"Expected a private zenodo.org link for record {RECORD} with ?token=..."
        )
    number = url.path.rstrip("/").split("/")[-1]
    if number not in LINK_RECORDS and number != latest_record():
        raise ValueError("Expected a private link for the ant morphology dataset.")
    return tokens[0]


def download(dest, token, record=RECORD):
    import requests

    base = f"https://zenodo.org/records/{record}"
    # Keep share cookies in memory and never surface URLs in exception messages.
    try:
        with requests.Session() as session:
            with session.get(base, params={"token": token}, timeout=(15, 60)) as page:
                if not page.ok:
                    raise ValueError(
                        f"Zenodo access failed (HTTP {page.status_code}). Check the private link."
                    )
            urls = [
                f"{base}/files/{dest.name}?download=1",
                f"https://zenodo.org/api/records/{record}/files/{dest.name}/content",
            ]
            for url in urls:
                with session.get(
                    url, params={"token": token}, stream=True, timeout=(15, 120)
                ) as response:
                    if response.status_code == 429:
                        raise ValueError("Zenodo rate limit reached. Try again later.")
                    if (
                        response.status_code != 200
                        or "text/html" in response.headers.get("Content-Type", "")
                    ):
                        continue
                    with dest.open("xb") as stream:
                        for block in response.iter_content(1024 * 1024):
                            stream.write(block)
                    return
    except requests.RequestException:
        raise ValueError(
            "Zenodo transfer failed. Check connectivity or use --archives DIR."
        ) from None
    raise ValueError(
        "Zenodo denied the download. Check the link or use --archives DIR."
    )


def storage_path(mode, storage):
    local = ROOT / "data"
    if storage is None and mode == "izar":
        scratch = Path(os.environ.get("SCRATCH") or f"/scratch/izar/{getpass.getuser()}")
        if not scratch.is_absolute() or not scratch.is_dir():
            raise ValueError(
                "Scratch unavailable. Specify --storage /path/to/private/data."
            )
        storage = scratch / "ant-morphology-prediction" / "data"
    if storage is None:
        return local.resolve()
    target = storage.expanduser().resolve()
    if os.path.lexists(local):
        if local.resolve() != target:
            raise ValueError(
                "data already exists elsewhere. Use a fresh checkout; nothing was replaced."
            )
    elif local in target.parents or target == ROOT or target in ROOT.parents:
        raise ValueError("Choose a separate dataset directory outside the checkout.")
    return target


def link_data(storage):
    local = ROOT / "data"
    if local.resolve() == storage:
        return
    try:
        local.symlink_to(storage, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
            raise
        # Windows without Developer Mode: a directory junction needs no symlink privilege.
        import _winapi

        _winapi.CreateJunction(str(storage), str(local))


def verify(path, kind):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256[kind]:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the archive version.")


def install(mode, storage, archives, kinds):
    storage = storage_path(mode, storage)
    pending = []
    for kind in kinds:
        target = storage / TARGETS[kind]
        if kind == "raw" and (storage / "mor_dig.RData").exists():
            raise ValueError(
                "Existing raw data directly under data/. Use --processed or a fresh checkout."
            )
        if os.path.lexists(target):
            marker = target / ".zenodo-sha256"
            if marker.is_file() and marker.read_text().strip() == SHA256[kind]:
                print(f"Already installed: {target}")
                continue
            raise ValueError(
                f"Refusing to replace {target}. Choose a fresh checkout or install only missing inputs."
            )
        pending.append(kind)
    token = share_token() if pending and archives is None else None
    storage.mkdir(mode=0o700, parents=True, exist_ok=True)
    for kind in pending:
        name = {"models": "ant_trained_models.zip", "artifacts": ARTIFACTS}.get(
            kind, f"Morphology_{kind}.zip"
        )
        record = RECORD
        if kind == "artifacts":
            if archives is None:
                record = latest_record()
            if (archives is None and record in LINK_RECORDS) or (
                archives is not None and not (archives.expanduser() / name).is_file()
            ):
                message = f"{name} unavailable. Get the private ZIP and use --artifacts --archives DIR."
                if len(kinds) == 1:
                    raise ValueError(message)
                print(f"Skipping optional historical audit files. {message}")
                continue
        target = storage / TARGETS[kind]
        with tempfile.TemporaryDirectory(dir=storage, prefix=".install-") as tmp:
            stage = Path(tmp)
            if archives is None:
                path = stage / name
                print(f"Downloading {name}...", flush=True)
                download(path, token, record)
            else:
                path = archives.expanduser() / name
            print(f"Checking and extracting {name}...", flush=True)
            verify(path, kind)
            # Only the pinned archives reach extraction.
            with zipfile.ZipFile(path) as z:
                if (
                    sum(i.file_size for i in z.infolist())
                    > shutil.disk_usage(stage).free
                ):
                    raise ValueError(f"Not enough disk space for {name}")
                z.extractall(stage / "files")
            source = stage / "files"
            if kind == "processed":
                source /= "unified_protocol"
            (source / ".zenodo-sha256").write_text(SHA256[kind] + "\n")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            print(f"Installed: {target}")
    link_data(storage)
    print(f"Ready: {ROOT / 'data'} -> {storage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["local", "izar"], default="local")
    parser.add_argument(
        "--storage", type=Path, help="External data directory to link as data/"
    )
    parser.add_argument(
        "--archives",
        type=Path,
        help="Use ZIPs in this directory without contacting Zenodo",
    )
    selection = parser.add_mutually_exclusive_group()
    for kind in (*TARGETS, "all"):
        selection.add_argument(
            "--" + kind, action="store_const", dest="kind", const=kind
        )
    args = parser.parse_args()
    kinds = [args.kind] if args.kind else ["raw", "processed"]
    if args.kind == "all":
        kinds = list(TARGETS)
    try:
        install(args.mode, args.storage, args.archives, kinds)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
