from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import re

import pytest

import neubau
import neubau.builders
import neubau.factories
import neubau.node_types
import neubau.persistence

REPOSITORY = Path(__file__).resolve().parents[2]
README_PATH = REPOSITORY / "README.md"
GUIDE_PATHS = sorted((REPOSITORY / "docs" / "guides").rglob("*.md"))
LINKING_PATHS = [
    *(REPOSITORY / name for name in ("README.md", "llms.txt", "CHANGELOG.md", "CONTRIBUTING.md")),
    *sorted(path for path in (REPOSITORY / "docs").rglob("*.md") if "_build" not in path.parts),
]
FENCE_PATTERN = re.compile(r"^```(?P<info>[^\n]*)\n(?P<body>.*?)^```[ \t]*(?:\n|\Z)", re.MULTILINE | re.DOTALL)
LINK_PATTERN = re.compile(r"\]\((?P<target>[^)\s]+)\)")
REPOSITORY_LINK_PATTERN = re.compile(
    r"^https://(?:github|raw\.githubusercontent)\.com/scidax/neubau/(?:(?:blob|tree)/)?main/"
)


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


def run_example(
    path: Path,
    example: CodeBlock,
    expected_output: CodeBlock | None,
    namespace: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run one block in ``namespace`` and compare what it prints with the output block after it."""

    # Padded so that tracebacks show the line numbers of the page
    exec(compile("\n" * example.line + example.body, str(path), "exec"), namespace)
    printed = capsys.readouterr().out
    if expected_output is not None:
        assert normalize_output(printed) == normalize_output(expected_output.body), f"{path}:{expected_output.line}"


README_TEXT = README_PATH.read_text(encoding="utf-8")
README_EXAMPLES = python_examples(README_TEXT)
GUIDES_WITH_EXAMPLES = [path for path in GUIDE_PATHS if python_examples(path.read_text(encoding="utf-8"))]


def test_readme_and_guides_have_python_examples() -> None:
    assert len(README_EXAMPLES) >= 1
    assert len(GUIDES_WITH_EXAMPLES) >= 1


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
    # Every block of the README is complete. Saved parts land in tmp_path
    monkeypatch.chdir(tmp_path)
    run_example(README_PATH, example, expected_output, {"__name__": "readme_example"}, capsys)


@pytest.mark.parametrize(
    "path", GUIDES_WITH_EXAMPLES, ids=[path.relative_to(REPOSITORY).as_posix() for path in GUIDES_WITH_EXAMPLES]
)
def test_guide_python_examples_run(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The blocks of a guide build on each other, so they run in order in one namespace
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "guide_example"}
    for example, expected_output in python_examples(path.read_text(encoding="utf-8")):
        run_example(path, example, expected_output, namespace, capsys)


def test_readme_links_are_absolute() -> None:
    # PyPI shows the README without the repository around it, so relative links would break there.
    relative_links = [target for target in LINK_PATTERN.findall(README_TEXT) if not target.startswith("https://")]
    assert relative_links == []


@pytest.mark.parametrize("path", LINKING_PATHS, ids=[path.relative_to(REPOSITORY).as_posix() for path in LINKING_PATHS])
def test_links_lead_to_files_of_the_repository(path: Path) -> None:
    # The build of the website checks the links between its pages, but not those to other files
    missing = []
    prose = FENCE_PATTERN.sub("", path.read_text(encoding="utf-8"))
    for target in LINK_PATTERN.findall(prose):
        file = REPOSITORY_LINK_PATTERN.sub("", target).partition("#")[0]
        folder = path.parent if file == target.partition("#")[0] else REPOSITORY
        if file and ":" not in file and not (folder / file).exists():
            missing.append(target)
    assert missing == []


def test_the_reference_has_every_public_class_and_function() -> None:
    pages = (REPOSITORY / "docs" / "guides" / "reference" / "api").glob("*.md")
    text = "".join(page.read_text(encoding="utf-8") for page in pages)
    documented = set(re.findall(r"auto(?:class|function):: [\w.]+\.(\w+)", text))
    # BaseNode is another name of Node, and format_device_mismatch writes an error message
    left_out = {"BaseNode", "format_device_mismatch"}
    for module in (neubau, neubau.builders, neubau.factories, neubau.node_types, neubau.persistence):
        members = {name: getattr(module, name) for name in module.__all__}
        public = {name for name, member in members.items() if inspect.isclass(member) or inspect.isfunction(member)}
        assert public - documented - left_out == set(), module.__name__
