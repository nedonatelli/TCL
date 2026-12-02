"""Python code blocks of a reStructuredText page, as the docs gates see them.

Shared by ``tests/contract/test_docs_code_blocks.py``, which executes every
prose page, and ``scripts/generate_tutorial_plots.py``, which plots what a
tutorial's own code computes.
"""

import re

_BLOCK_RE = re.compile(r"^(\s*)\.\. code-block:: python\s*$")


def extract_blocks(rst_path):
    """Return [(first_line_number, code)] for each python block on a page."""
    lines = rst_path.read_text(encoding="utf-8").splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        m = _BLOCK_RE.match(lines[i])
        if not m:
            i += 1
            continue
        base_indent = len(m.group(1))
        i += 1
        while i < len(lines) and (
            not lines[i].strip() or re.match(r"^\s+:\w", lines[i])
        ):
            i += 1
        block = []
        indent = None
        start_line = i + 1
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                block.append("")
                i += 1
                continue
            cur = len(line) - len(line.lstrip())
            if cur <= base_indent:
                break
            if indent is None:
                indent = cur
            block.append(line[indent:] if len(line) >= indent else line.strip())
            i += 1
        while block and not block[-1]:
            block.pop()
        if block:
            blocks.append((start_line, "\n".join(block)))
    return blocks
