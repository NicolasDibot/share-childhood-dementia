from __future__ import annotations

import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {
    ".py",
    ".R",
    ".md",
    ".txt",
    ".yml",
    ".yaml",
    ".cff",
    ".lock",
    ".toml",
    ".gitignore",
    ".gitattributes",
}
PROHIBITED_DATA_SUFFIXES = {
    ".csv",
    ".tsv",
    ".dta",
    ".sav",
    ".sas7bdat",
    ".parquet",
    ".feather",
    ".rds",
    ".rda",
    ".zip",
}


def repository_files() -> list[Path]:
    if (ROOT_DIR / ".git").exists():
        tracked = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT_DIR,
            capture_output=True,
            check=True,
        ).stdout.split(b"\0")
        return [
            ROOT_DIR / item.decode()
            for item in tracked
            if item and (ROOT_DIR / item.decode()).is_file()
        ]
    return [
        path
        for path in ROOT_DIR.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
        and "outputs" not in path.parts
        and not ("data" in path.parts and path != ROOT_DIR / "data" / "README.md")
    ]


def test_repository_contains_no_data_files() -> None:
    prohibited = [
        path.relative_to(ROOT_DIR)
        for path in repository_files()
        if path.suffix.lower() in PROHIBITED_DATA_SUFFIXES
    ]
    assert prohibited == []


def test_repository_contains_no_local_paths_or_generation_markers() -> None:
    forbidden = [
        "/" + "Users/",
        "Chat" + "GPT",
        "Open" + "AI",
        "Co" + "dex",
        "Clau" + "de",
        "Gem" + "ini",
        "language " + "model",
        "generated " + "by",
        "gh" + "o_",
    ]
    findings: list[str] = []
    for path in repository_files():
        if path.suffix not in TEXT_SUFFIXES and path.name not in {
            "Makefile",
            "LICENSE",
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in forbidden:
            if marker.casefold() in text.casefold():
                findings.append(f"{path.relative_to(ROOT_DIR)}: {marker}")
    assert findings == []


def test_repository_has_no_large_tracked_artifacts() -> None:
    large = [
        path.relative_to(ROOT_DIR)
        for path in repository_files()
        if path.stat().st_size > 2_000_000
    ]
    assert large == []
