"""Every file the README points at has to be in the repository."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_files_linked_in_the_readme_are_committed():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r'(?:src|srcset)="([^"]+)"|\]\(([^)#]+)\)', readme)
    files = {a or b for a, b in links if not (a or b).startswith("http")}
    listed = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert files and files <= set(listed.stdout.splitlines())
