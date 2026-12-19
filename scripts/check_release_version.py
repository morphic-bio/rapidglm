"""Check all package versions before building a release or prerelease."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(tag):
    match = re.fullmatch(r"v(\d+\.\d+\.\d+)(?:-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?", tag)
    if not match:
        raise SystemExit(f"Expected vX.Y.Z with an optional prerelease suffix, got {tag!r}")
    version = match.group(1)
    fields = {
        "CMakeLists.txt": r"^project\(rapidglm VERSION (\S+) ",
        "include/rapidglm/rapidglm.hpp": r'^inline constexpr const char \*version = "([^"]+)";$',
        "bindings/python/rapidglm/__init__.py": r'^__version__ = "([^"]+)"$',
        "bindings/r/DESCRIPTION": r"^Version: (\S+)$",
        "bindings/rust/Cargo.toml": r'^\[package\]\n(?:[^\[\n][^\n]*\n)*?version = "([^"]+)"$',
    }
    for path, pattern in fields.items():
        found = re.findall(pattern, (ROOT / path).read_text(), re.MULTILINE)
        if found != [version]:
            raise SystemExit(f"{path} must declare version {version} once, found {found}")
    print(f"All {len(fields)} versions match {tag}")


if __name__ == "__main__":
    check(sys.argv[1])
