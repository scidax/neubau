# Contributing to NEUBAU

Bug reports, questions and pull requests are welcome. NEUBAU is pre-alpha, so public signatures may change when
that improves the design.

## Set up

You need Python 3.12, 3.13 or 3.14 and [Poetry](https://python-poetry.org/). Clone the repository and install the
package with its development tools (ruff, pytest, pytest-cov and mypy):

```bash
git clone https://github.com/scidax/neubau.git
cd neubau
poetry install
```

The [MNIST example](https://github.com/scidax/neubau/blob/main/examples/mnist_example.py) also needs TorchVision,
which is in an optional dependency group:

```bash
poetry install --with examples
poetry run python examples/mnist_example.py
```

## Checks

Run the linter, the formatter check, the type checker and the tests inside the Poetry environment:

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy
poetry run pytest
```

CI runs the same checks on Python 3.12, 3.13 and 3.14 for every push and pull request. A second job runs the tests
with the oldest PyTorch and NumPy that `pyproject.toml` allows, on Python 3.12; when you raise those lower bounds,
raise the versions in that job of `.github/workflows/ci.yml` too. A third job builds the wheel and sdist, checks them
with `twine check` and imports `neubau` from the installed wheel. Tests that need a CUDA device are skipped without
one, so run them on a GPU machine when you change GPU code paths.

A fourth job installs [Hugging Face Transformers](https://github.com/huggingface/transformers) and compares NEUBAU's
GPT-2, Llama, Mistral, Qwen2, Qwen3 and Phi-3 with Transformers' models
(`tests/integration/test_gpt2_transformers.py`, `tests/integration/test_llama_transformers.py`). Transformers is no
dependency of NEUBAU, not even a development one, so the other jobs skip those tests. To run them locally, install
Transformers into the Poetry environment, for example with `poetry run pip install transformers`. The tests download
nothing: they build small models with random weights.

Formatting-only commits are listed in `.git-blame-ignore-revs`. GitHub skips them in its blame view; to do the same
locally, run `git config blame.ignoreRevsFile .git-blame-ignore-revs`.

## Tests

- Add or update tests when behaviour changes.
- Test larger features with integration tests in `tests/integration/` that follow real user workflows. Unit tests
  go to `tests/unit/`.
- Use small synthetic data that follows the shapes of real data.
- Mark tests that take longer than 10 seconds with `@pytest.mark.slow`.
- Use `torch.equal(...)` for exact tensor checks and `torch.allclose(...)` for approximate ones.
- Use pytest's `tmp_path` for persistence, checkpoint and generated-data tests.

`tests/unit/test_readme.py` runs every ```` ```python ```` block of the README in a temporary directory, so the
examples cannot drift from the code. Keep each block complete, with its imports, and fast. A ```` ```text ```` block
right after a Python block is the output that block must print. A block that cannot run is marked
```` ```python no-run ````. Links in the README must be absolute URLs, because PyPI shows the README without the
repository around it.

## Code style and architecture

[AGENTS.md](https://github.com/scidax/neubau/blob/main/AGENTS.md) holds the style guide for people and coding
agents: type hints on new signatures, a docstring on every library class, function and method, `ValueError` with
the actual and expected values for invalid input, and the import order.
[docs/architecture.md](https://github.com/scidax/neubau/blob/main/docs/architecture.md) describes the design and
the invariants that changes to the core must keep.

## Proposing changes

- For a bug, [open an issue](https://github.com/scidax/neubau/issues) with a short script that reproduces it and
  the versions of NEUBAU, PyTorch and Python.
- Open an issue before a larger change, such as a new dependency, a new design pattern like a plugin system or a
  base-class hierarchy, or a refactor that touches unrelated subsystems.
- Keep pull requests small and focused. When behaviour or a signature changes, update the call sites, tests,
  examples, the README and `docs/architecture.md` in the same pull request.
- Add a line for each notable change at the end of the `## Unreleased` list in
  [CHANGELOG.md](https://github.com/scidax/neubau/blob/main/CHANGELOG.md).
- CI must pass before a pull request is merged.

## Releasing

Maintainers release from `main`. Publishing needs a one-time setup: PyPI and TestPyPI list this repository's
`release.yml` as a trusted publisher, for the GitHub environments `pypi` and `testpypi`, and the `pypi`
environment accepts deployments only from tags matching `v*`.

1. Run the speed test on the release candidate, `python -m benchmarks.speed run` on the CPU and, on a CUDA GPU,
   `python -m benchmarks.speed run --device cuda --size medium --dtype bfloat16`, add the results to
   `benchmarks/results/` and compare each with the last result of the same machine and settings through
   `python -m benchmarks.speed compare OLD NEW` (see `benchmarks/speed.py`).
2. Set the version in `pyproject.toml` and change the `## Unreleased` heading of `CHANGELOG.md` to the version and
   the release date, as in `## 0.2.0 (YYYY-MM-DD)`.
3. Optionally, run the Release workflow by hand from the Actions tab. It publishes the selected branch to
   TestPyPI, which accepts each version only once.
4. Merge the release commit into `main`, tag it as `v` plus the version, for example `v0.2.0`, and push the tag.
   The Release workflow runs the CI checks, checks that the tag is on `main`, matches `pyproject.toml` and has its
   `CHANGELOG.md` heading, builds the wheel and sdist, and publishes them to PyPI through trusted publishing.
