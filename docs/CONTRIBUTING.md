# Contributing
Bug reports, questions and pull requests are welcome. neubau is pre-alpha, so public signatures may change when that
improves the design.

## Report a bug
[Open an issue](https://github.com/scidax/neubau/issues) with a short script that reproduces it, the error with its
traceback, and the versions of neubau, PyTorch and Python.

## Propose a change
Small fixes don't need an issue. Open one before you start with a larger change, such as a new dependency, a new design
pattern like a plugin system or a base-class hierarchy, or a refactor over unrelated parts, so the effort isn't lost. The
[roadmap](planning/roadmap.md) lists what's planned, the [ideas](planning/ideas.md) what could follow, and the
[archive](planning/archive.md) what was built or retired.

## Make the change
| Page | What it explains |
|---|---|
| [Working with the repo](architecture/contributing/development.md) | How to set up the development and add a node type, a layer option or a run setting |
| [Tests](architecture/contributing/tests.md) | Which test a change needs and how to run them |
| [Principles](architecture/principles.md) | What neubau values, and the rules that changes of the core keep |
| [Structure of the repo](architecture/structure.md) | What is where, and what happens when a network runs |
| [Core concepts](architecture/core_concepts/index.md) | How the parts work inside, and why they are implemented as they are |
| [AGENTS.md](../AGENTS.md) | The rules for the code and the docs in short, for people and coding agents |

The most important rules:
- One topic per pull request, without unrelated renames or refactors
- When behaviour or a signature changes, the call sites, tests, examples and docs change with it in the same pull request
- Run the four [checks](architecture/contributing/development.md#everyday-commands) before you open the pull request
- A change that users notice gets a line at the end of the `## Unreleased` list in [CHANGELOG.md](../CHANGELOG.md)

## Open the pull request
Work on a branch and open the pull request against `main`. Its description says what changes and why, and which tests
ran. The CI has to pass before it's merged.

## Licence
neubau has the [MIT licence](../LICENSE). By opening a pull request you agree that your contribution is published under
it. Don't add code whose licence doesn't allow this, and name the source of what you adapt.
