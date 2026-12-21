import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_DIRS = ("src", "packages", "tests", "examples", "benchmarks")
_HEADER_COMMENT = re.compile(
    r"#\s*(Copyright \(c\)|SPDX-License-Identifier:|Derived from|Vendored)"
)
_NOTICE = "THIRD_PARTY_NOTICES.md"
_PACKAGES_SHIPPING_DERIVED_CODE = ("chestnut-pci", "chestnut-runtime")


def _python_files() -> list[Path]:
    return sorted(
        path
        for directory in _SOURCE_DIRS
        for path in (REPO_ROOT / directory).rglob("*.py")
        if not {"__pycache__", "build", ".venv"} & set(path.parts)
    )


def test_python_files_carry_no_copyright_or_provenance_header() -> None:
    files = _python_files()
    assert files
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in files
        if _HEADER_COMMENT.match(path.read_text(encoding="utf-8").lstrip().split("\n", 1)[0])
    ]
    assert offenders == [], f"attribution belongs in {_NOTICE}, not in file headers"


def test_each_package_ships_the_root_third_party_notices() -> None:
    root_notice = (REPO_ROOT / _NOTICE).read_text(encoding="utf-8")
    for package in _PACKAGES_SHIPPING_DERIVED_CODE:
        package_notice = REPO_ROOT / "packages" / package / _NOTICE
        assert package_notice.read_text(encoding="utf-8") == root_notice, (
            f"{package_notice.relative_to(REPO_ROOT)} must be a verbatim copy of {_NOTICE}"
        )
