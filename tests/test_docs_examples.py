"""Run the Python examples in the README and the docs so they cannot drift from the API."""

import re
import textwrap
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BLOCKS = {
    "README.md": re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE),
    "docs/index.rst": re.compile(r"^\.\. code-block:: python\n\n((?: {3}.*\n|\n)+)", re.MULTILINE),
}


@pytest.mark.parametrize("doc", PYTHON_BLOCKS)
def test_python_examples_run(doc: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    blocks = [textwrap.dedent(b) for b in PYTHON_BLOCKS[doc].findall((ROOT / doc).read_text())]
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
