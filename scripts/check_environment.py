"""Inspect the current Python environment and optionally add absent packages."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
TORCH = {"torch", "torchvision"}
OPENCV = {"opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless"}


def installed():
    return {canonicalize_name(d.metadata["Name"]): d.version
            for d in metadata.distributions() if d.metadata["Name"]}


def inspect(requirements, versions):
    missing, mismatches = [], []
    for req in requirements:
        name = canonicalize_name(req.name)
        current = versions.get(name)
        if current is None:
            missing.append(req)
            status = "MISSING"
        elif not req.specifier.contains(current, prereleases=True):
            mismatches.append(req)
            status = "VERSION MISMATCH"
        else:
            status = "OK"
        print(f"{str(req):36} {current or '-':18} {status}")
    return missing, mismatches


def plan_install(missing, versions, directory):
    """Constrain even indirect dependencies to protect installed builds."""
    names = {canonicalize_name(r.name) for r in missing}
    if names & TORCH:
        raise ValueError("Install matching torch and torchvision builds first. See README.")
    if "opencv-python-headless" in names and OPENCV & versions.keys():
        raise ValueError("Another OpenCV build already provides cv2. Use a separate environment.")
    constraints = directory / "constraints.txt"
    report = directory / "plan.json"
    constraints.write_text("".join(f"{k}=={v}\n" for k, v in versions.items()), encoding="utf8")
    subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--report",
                    str(report), "-c", str(constraints), *map(str, missing)], check=True)
    additions = []
    for item in json.loads(report.read_text(encoding="utf8"))["install"]:
        package = item["metadata"]
        name = canonicalize_name(package["name"])
        if name in versions or name in TORCH or (
            name.startswith("opencv-") and (OPENCV | {"opencv-python-headless"}) & versions.keys()
        ):
            raise ValueError(f"Refusing to replace an existing package or GPU build: {name}")
        additions.append(f"{name}=={package['version']}")
    return additions


def install_missing(missing, versions):
    with tempfile.TemporaryDirectory() as tmp:
        additions = plan_install(missing, versions, Path(tmp))
    if additions:
        print("Adding", ", ".join(additions), flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", *additions], check=True)
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


def check_torch(versions):
    if "torch" not in versions:
        return False
    try:
        import torch
        if torch.cuda.is_available():
            print("CUDA", torch.version.cuda, "-", torch.cuda.get_device_name(0))
        else:
            print("CUDA unavailable. Use --device cpu.")
        if "torchvision" in versions:
            import torchvision
            print("torchvision import OK", torchvision.__version__)
        return True
    except Exception as exc:
        print(f"PyTorch runtime error: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-missing", action="store_true",
                        help="Add missing dependencies without replacing installed packages")
    args = parser.parse_args()
    requirements = [Requirement(line) for line in (ROOT / "requirements.txt").read_text(
        encoding="utf8").splitlines() if line.strip() and not line.startswith("#")]
    python_ok = sys.version_info[:2] == (3, 10)
    print(sys.executable)
    print("Python", sys.version.split()[0], "OK" if python_ok else "Expected Python 3.10")
    versions = installed()
    missing, mismatches = inspect(requirements, versions)
    if args.install_missing and missing:
        if not python_ok:
            parser.error("Use Python 3.10 for automatic installation.")
        try:
            install_missing(missing, versions)
        except (ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        versions = installed()
        missing, mismatches = inspect(requirements, versions)
    runtime_ok = check_torch(versions)
    print(f"{len(missing)} missing, {len(mismatches)} version mismatches")
    return int(bool(missing or mismatches or not python_ok or not runtime_ok))


if __name__ == "__main__":
    raise SystemExit(main())
