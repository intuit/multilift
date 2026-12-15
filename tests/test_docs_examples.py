"""Run the Python examples in the README and the docs so they cannot drift from the API."""

import re
import textwrap
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)

# The README and every Markdown page of the docs with Python examples, skipping build output.
DOCS = [
    "README.md",
    *sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "docs").rglob("*.md")
        if "_build" not in path.parts and PYTHON_BLOCK.search(path.read_text())
    ),
]


def test_docs_pages_are_found():
    assert {"README.md", "docs/quickstart.md", "docs/guide/policies.md"} <= set(DOCS)


@pytest.mark.parametrize("doc", DOCS)
def test_python_examples_run(doc: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    blocks = [textwrap.dedent(b) for b in PYTHON_BLOCK.findall((ROOT / doc).read_text())]
    assert blocks, f"no Python examples found in {doc}"

    # The blocks build on each other, so they share one namespace and run in order.
    monkeypatch.chdir(tmp_path)  # examples may save files to the working directory
    namespace: dict = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, block in enumerate(blocks, start=1):
            exec(compile(block, f"{doc} python block {i}", "exec"), namespace)

    # Deprecation warnings point at the calling line, so these are deprecated calls in the docs.
    deprecated = [
        f"{w.filename}:{w.lineno}: {w.message}"
        for w in caught
        if issubclass(w.category, DeprecationWarning) and w.filename.startswith(doc)
    ]
    assert not deprecated, "\n".join(deprecated)
