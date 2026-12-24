"""Build the release ZIP from git-tracked files only.

Guarantees no caches (.ruff_cache, __pycache__), local databases,
secrets or build artefacts can leak into the ZIP: if git does not
track it, it does not ship.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from version import APP_VERSION  # noqa: E402


def main():
    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    out = ROOT.parent / f"datajaanch-v{APP_VERSION}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in tracked:
            archive.write(ROOT / name, f"datajaanch/{name}")
    names = zipfile.ZipFile(out).namelist()
    junk = [n for n in names if "__pycache__" in n
            or ".ruff_cache" in n or n.endswith((".db", ".pyc"))]
    assert not junk, f"junk in zip: {junk}"
    print(f"{out} — {len(names)} files, 0 junk entries")


if __name__ == "__main__":
    main()
