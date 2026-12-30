# AGENTS.md

## Quick Start

- Python: `>=3.12,<3.15`
- Package manager: Poetry
- Install dependencies: `poetry install`
- Run commands through Poetry: `poetry run <command>`
- Testing with `poetry run pytest`
- Linting with `poetry run ruff check .`, formatting with `poetry run ruff format .` and type checking with `poetry run mypy`

## Agent Style Guide

These defaults apply repo-wide unless a task explicitly says otherwise.

### Architecture Best Practices
- Read `README.md`, `docs/architecture/principles.md` and `docs/architecture/structure.md` to gain information about the project. `docs/architecture/implementation_decisions/` explains why each part works as it does; read the page of a part before you change it
- Prefer small, focused patches that preserve the current architecture and tests
- Avoid implementing wrappers that don't add much value and just call the wrapped function directly
- Folders and their python files are logical units. Place new functionality in the location that best fits its purpose. Only if the new functionality does not fit any existing location create a new file/folder.
- Avoid implementing new functions or classes that can be expressed by or integrated into existing functionality
- Make use of existing functionality as much as possible
- When implementing new functionality, make sure it's compatible with existing code. If necessary, adapt existing code to stay consistent with across the repository
- The project is pre-alpha. Prefer changing public signatures when doing so improves the design. Backwards compatibility is not important at this stage
- Update call sites, examples, and tests in the same patch when a signature changes
- Avoid unrelated renames or refactors
- Prefer adding parameters with defaults when that is enough
- Ask before adding or changing external dependencies
- Ask before introducing major new design patterns such as plugin systems, new base-class hierarchies, or broad protocol rewrites
- Ask before large refactors that touch unrelated subsystems
- Prefer incremental improvements over speculative rewrites

### Code Style
- Add type hints for all new function and method signatures, including return types
- Handle imports consistently across the repository
- Prefer built-in type syntax supported by Python 3.12, such as `list[str]`, `dict[str, Tensor]`, and `Path | None`
- Avoid over-annotating trivial local variables when the value is obvious
- Prefer explicit descriptive names over terse names
- Avoid unclear names like `tmp`, `data`, `obj`, and `thing` unless scope is extremely small and meaning is obvious
- Use this ordering: 1. Standard library imports, 2. Third-party imports, 3. Local `neubau.*` imports
- Use 4-space indentation
- Keep line lengths reasonably short and wrap long expressions with parentheses
- Use blank lines to separate logical sections
- Raise `ValueError` for invalid user-provided values, graph structure problems, schema mismatches, missing nodes, invalid ports, invalid training config, and device mismatches
- Include actual and expected values in error messages where practical
- Prefer early validation
- Avoid broad exception handling unless you can add actionable context or convert external failures into deterministic test skips

### Documentation
- Write British English in docs, docstrings, comments, error messages, and commit messages, with -ise spellings (`behaviour`, `initialise`, `normalisation`, `modelling`). Keep the spelling of code identifiers and API names, which stay as they are (`initialized_in_network`, PyTorch's `optimizer`)
- Add a docstring to every class, function, and method in library code
- A module may open with a docstring that says what it provides and how its parts fit together; keep it to what a reader needs before the code
- Do not add docstrings to pytest test functions
- Keep docstrings concise, usually 1-4 lines for shorter functions. Larger, more complex function can warrant longer docstrings
- Include tensor shapes, dict schemas, coordinate conventions, or data formats when they are important for correct use
- Do not mechanically list every argument and return value when the signature and types already make them obvious
- Make use of short comments that guide the reader through non-obvious logic
- For new functions or methods longer than about 10 lines, use phase comments when helpful, such as `# Validate inputs`, `# Normalise inputs`, `# Core computation`, `# Assemble outputs`, and `# Update state`
- `tests/unit/test_docs_examples.py` runs the Python blocks of README.md and of the guides and compares their output with the `text` block right after them. Keep the blocks fast. Those of the README run one by one, so each is complete; those of a guide run in order and build on each other. A block that cannot run in the tests starts with ` ```python no-run `
- Write neubau and neubau-lm in lower case, also at the start of a sentence. The capital letters of the front pages and headers are lettering that `docs/resources/style.css` sets
- Use absolute links in the README, since PyPI shows it without the repository, and relative ones in `docs`

### Docs And Results
- `docs/guides` explains how to use neubau, `docs/architecture` how it works and how it was tested, `docs/planning` what comes next. Update the pages a change affects in the same patch
- A feature without a guide is not finished. A first step goes into `docs/guides/getting_started`, everything else into `docs/guides/advanced`, and a new page is linked from the `index.md` of its folder, which is also the navigation of the website
- `docs/guides/reference/api` is built from the docstrings. A new public name is added to its page there
- Write guides for somebody who has never seen neubau: short sentences, the goal first, an example that runs, then the choices
- `docs/architecture/reports` holds the newest results that show how well neubau works, with the hardware, the versions and the date. It is no log of all runs: replace an old result, and name what was not measured
- A finished item of `docs/planning/roadmap.md` moves to `docs/planning/archive.md` in a line or two, and a retired one with the reason
- `poetry run python -m sphinx -W --keep-going -b html docs docs/_build/html` builds the website (`poetry install --with docs`); a warning fails the build

### Testing Guidance

- Add or update tests when behaviour changes
- Test larger features & functionality with integration tests that duplicate user workflows in order to be close to real-world usage of the framework
- Use synthetic data for fast tests. Synthetic data should follow real data examples however
- Mark tests with runtime >10sec with `@pytest.mark.slow`
- Use `torch.equal(...)` for exact tensor checks and `torch.allclose(...)` for approximate checks
- Use `tmp_path` for persistence, checkpoint, and generated-data tests

### Generated And Local Files

- Preserve unrelated user changes in dirty worktrees

### Development Alongside neubau-lm

- neubau and neubau-lm, the language-model project built on it, are developed in parallel. A capability neubau-lm needs is built here on a feature branch and used from a neubau-lm branch straight away. It reaches `main` and a release in due course, and neither side waits for the release
- Build such a capability for neubau's own users too: general, documented and tested here, not shaped around one neubau-lm call site

### Known Project Priorities

- Keep the graph core reliable and PyTorch-native
- Maintain node, network & checkpoint persisting correctness as training features evolve
