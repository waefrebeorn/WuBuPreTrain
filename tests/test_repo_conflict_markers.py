"""Deterministic repository hygiene checks for committed merge markers."""

from __future__ import annotations

from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKERS = ("<<<<<<< ", "=======", ">>>>>>> ")


def _markdown_files() -> list[Path]:
    paths = set(REPO_ROOT.glob("*.md"))
    docs = REPO_ROOT / "docs"
    if docs.is_dir():
        paths.update(docs.rglob("*.md"))
    return sorted(p for p in paths if ".git" not in p.parts)


class ConflictMarkerTests(unittest.TestCase):
    def test_markdown_has_no_committed_conflict_markers(self) -> None:
        offenders: list[str] = []
        for path in _markdown_files():
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(),
                1,
            ):
                if any(line.startswith(marker) for marker in MARKERS):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")
        self.assertEqual(offenders, [], f"conflict markers in: {offenders}")


if __name__ == "__main__":
    unittest.main()
