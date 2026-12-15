from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pytest

README_PATH = Path(__file__).resolve().parents[2] / "README.md"
FENCE_PATTERN = re.compile(r"^```(?P<info>[^\n]*)\n(?P<body>.*?)^```[ \t]*(?:\n|\Z)", re.MULTILINE | re.DOTALL)
LINK_PATTERN = re.compile(r"\]\((?P<target>[^)\s]+)\)")


@dataclass(frozen=True, slots=True)
class CodeBlock:
    """One fenced code block: its info string, its body and where it sits in the file."""

    info: str
    body: str
    line: int
    start: int
    end: int


def read_code_blocks(text: str) -> list[CodeBlock]:
    """Return the top-level fenced code blocks of a markdown text in file order."""

    return [
        CodeBlock(
            info=match["info"].strip(),
            body=match["body"],
            line=text.count("\n", 0, match.start()) + 1,
            start=match.start(),
            end=match.end(),
        )
        for match in FENCE_PATTERN.finditer(text)
    ]


def python_examples(text: str) -> list[tuple[CodeBlock, CodeBlock | None]]:
    """Return the runnable python blocks, each with the block that shows its output.

    A block marked ```python runs unless its info string also contains `no-run`, as in
    ```python no-run. A ```text block that directly follows it, with only blank lines in
    between, is the output the python block must print.
    """

    blocks = read_code_blocks(text)
    examples: list[tuple[CodeBlock, CodeBlock | None]] = []
    for index, block in enumerate(blocks):
        words = block.info.split()
        if not words or words[0] != "python" or "no-run" in words[1:]:
            continue
        expected_output = None
        if index + 1 < len(blocks):
            following = blocks[index + 1]
            if following.info == "text" and not text[block.end : following.start].strip():
                expected_output = following
        examples.append((block, expected_output))
    return examples


def normalize_output(text: str) -> str:
    """Drop trailing whitespace on each line and blank lines at both ends."""

    return "\n".join(line.rstrip() for line in text.strip("\n").splitlines()).strip("\n")


README_TEXT = README_PATH.read_text(encoding="utf-8")
README_EXAMPLES = python_examples(README_TEXT)


def test_readme_has_python_examples() -> None:
    assert len(README_EXAMPLES) >= 1


@pytest.mark.parametrize(
    ("example", "expected_output"),
    README_EXAMPLES,
    ids=[f"README.md:{example.line}" for example, _ in README_EXAMPLES],
)
def test_readme_python_example_runs(
    example: CodeBlock,
    expected_output: CodeBlock | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Run in tmp_path so that saved parts land there; pad the source so tracebacks show README line numbers.
    monkeypatch.chdir(tmp_path)
    code = compile("\n" * example.line + example.body, str(README_PATH), "exec")
    exec(code, {"__name__": "readme_example"})

    printed = capsys.readouterr().out
    if expected_output is not None:
        assert normalize_output(printed) == normalize_output(expected_output.body)


def test_readme_links_are_absolute() -> None:
    # PyPI shows the README without the repository around it, so relative links would break there.
    relative_links = [target for target in LINK_PATTERN.findall(README_TEXT) if not target.startswith("https://")]
    assert relative_links == []
