"""Print the CHANGELOG.md section of one version (used by the release workflow).

    python .github/scripts/release_notes.py 0.7.1 [CHANGELOG.md]

Exits with an error if the version has no section, so a tag can't be released
without notes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def section(text: str, version: str) -> str:
    head = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n", text, flags=re.M)
    if head is None:
        raise SystemExit(f"CHANGELOG.md has no section for {version}")
    rest = text[head.end():]
    end = re.search(r"^## \[|^\[[^\]]+\]: ", rest, flags=re.M)
    body = (rest[: end.start()] if end else rest).strip()
    if not body:
        raise SystemExit(f"the CHANGELOG.md section for {version} is empty")
    return body


if __name__ == "__main__":
    path = Path(sys.argv[2] if len(sys.argv) > 2 else "CHANGELOG.md")
    print(section(path.read_text(encoding="utf-8"), sys.argv[1]))
