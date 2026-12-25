"""Checks that the studio's Python environment is complete and usable.

Run by the installers, by start.bat when something looks wrong, and by hand:

    venv\\Scripts\\python scripts\\check_install.py            (Linux / macOS: venv/bin/python scripts/check_install.py)

Exit code 0 means every required part works.  Optional parts only produce a warning.
Nothing is installed or changed.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# import name -> distribution name, for packages where they differ
IMPORT_NAMES = {
    "opencv-python": "cv2",
    "pillow": "PIL",
    "python-multipart": "python_multipart",
    "pytest-asyncio": "pytest_asyncio",
}
OPTIONAL = {"bitsandbytes", "prodigyopt", "pytest", "pytest-asyncio"}
OPTIONAL_NOTE = {
    "bitsandbytes": "8-bit AdamW is not offered; the trainer uses plain AdamW",
    "prodigyopt": "the Prodigy optimizer falls back to AdamW",
    "pytest": "only needed to run the test suite",
    "pytest-asyncio": "only needed to run the test suite",
}


def version_tuple(text: str) -> tuple:
    """'2.14.1+cu130' -> (2, 14, 1).  Good enough to compare against a minimum."""
    nums = re.findall(r"\d+", text.split("+")[0])
    return tuple(int(n) for n in nums[:4])


def read_requirements(path: Path) -> list[tuple[str, str]]:
    """[(distribution name, minimum version or '')] from requirements.txt, markers honoured."""
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        marker = ""
        if ";" in line:
            line, marker = (part.strip() for part in line.split(";", 1))
        if marker:
            m = re.match(r"platform_system\s*(==|!=)\s*[\"'](\w+)[\"']", marker)
            if m:
                import platform

                same = platform.system() == m.group(2)
                if (m.group(1) == "==") != same:
                    continue
        m = re.match(r"([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(?:>=\s*([0-9][0-9A-Za-z.]*))?", line)
        if m:
            out.append((m.group(1).lower(), m.group(2) or ""))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expect-build", default="", help="PyTorch build that should be installed: cu126, cu130 or cpu")
    ap.add_argument("--skip-app", action="store_true", help="do not import the studio itself")
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    def ok(text: str) -> None:
        print("  [ OK ]", text)

    def warn(text: str) -> None:
        print("  [WARN]", text)
        warnings.append(text)

    def fail(text: str) -> None:
        print("  [FAIL]", text)
        errors.append(text)

    v = sys.version_info
    if (3, 10) <= v[:2] < (3, 14):
        ok(f"Python {v[0]}.{v[1]}.{v[2]} ({sys.executable})")
    else:
        fail(f"Python {v[0]}.{v[1]} is not supported (3.10 - 3.13 is)")

    # PyTorch first: everything else depends on it
    torch = None
    try:
        import torch  # type: ignore

        build = torch.__version__.split("+", 1)[1] if "+" in torch.__version__ else "default"
        ok(f"torch {torch.__version__}")
        if args.expect_build and build not in (args.expect_build, "default"):
            fail(f"PyTorch build is '{build}', expected '{args.expect_build}'")
    except Exception as e:  # noqa: BLE001 - any import failure is the finding
        fail(f"torch cannot be imported: {type(e).__name__}: {e}")

    if torch is not None:
        try:
            import torchvision  # type: ignore
            from torchvision.ops import nms  # type: ignore

            # a torchvision built for another torch fails here, not at import
            nms(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([1.0]), 0.5)
            ok(f"torchvision {torchvision.__version__} matches torch")
        except Exception as e:  # noqa: BLE001
            fail(f"torchvision does not work with this torch: {type(e).__name__}: {e}")
        try:
            metadata.version("torchaudio")
            try:
                importlib.import_module("torchaudio")
            except Exception:  # noqa: BLE001
                fail("a stale torchaudio is installed and breaks imports: pip uninstall -y torchaudio")
        except metadata.PackageNotFoundError:
            pass
        try:
            if torch.cuda.is_available():
                x = torch.ones(4, device="cuda")
                assert float((x * 2).sum()) == 8.0
                free, total = torch.cuda.mem_get_info()
                ok(f"GPU: {torch.cuda.get_device_name(0)}, {total / 2**30:.1f} GB ({free / 2**30:.1f} GB free)")
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                ok("GPU: Apple Metal (MPS)")
            elif "+cu" in torch.__version__:
                warn("PyTorch has CUDA support but cannot use the graphics card (update the NVIDIA driver); training would run on the CPU")
            else:
                warn("no usable GPU: training runs on the CPU and is very slow")
        except Exception as e:  # noqa: BLE001
            warn(f"the graphics card failed a simple computation: {type(e).__name__}: {e}")

    for dist, minimum in read_requirements(ROOT / "requirements.txt"):
        if dist in ("torch", "torchvision"):
            continue
        optional = dist in OPTIONAL
        name = IMPORT_NAMES.get(dist, dist.replace("-", "_"))
        try:
            have = metadata.version(dist)
        except metadata.PackageNotFoundError:
            (warn if optional else fail)(f"{dist} is not installed" + (f" ({OPTIONAL_NOTE[dist]})" if optional else ""))
            continue
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            (warn if optional else fail)(f"{dist} {have} cannot be imported: {type(e).__name__}: {e}")
            continue
        if minimum and version_tuple(have) < version_tuple(minimum):
            (warn if optional else fail)(f"{dist} {have} is older than the required {minimum}")
            continue
        ok(f"{dist} {have}")

    if not args.skip_app and not errors:
        sys.path.insert(0, str(ROOT))
        try:
            importlib.import_module("app.main")
            ok("the studio imports")
        except Exception as e:  # noqa: BLE001
            fail(f"the studio cannot be imported: {type(e).__name__}: {e}")

    print()
    if errors:
        print(f"  {len(errors)} problem(s) found. Run the installer again (install.bat, or ./install.sh) to repair the environment.")
        return 1
    print("  Environment is complete." + (f" {len(warnings)} warning(s)." if warnings else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
