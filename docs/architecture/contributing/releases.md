# Releases
How to publish a version of neubau. Maintainers release from `main`.

- [Versions](#versions)
- [The steps of a release](#the-steps-of-a-release)
- [Set up once](#set-up-once)

## Versions
The version is in `pyproject.toml` and follows [semantic versioning](https://semver.org/): before 1.0 a new minor version
(0.4.0) can change the API and the save format, a patch (0.3.1) only fixes. [CHANGELOG.md](../../../CHANGELOG.md) names
what changes for users, first of all what they have to change themselves.

## The steps of a release
1. Run the speed test on the release candidate, on a CPU and on a CUDA GPU:
   ```bash
   python -m benchmarks.speed run
   ```
   ```bash
   python -m benchmarks.speed run --device cuda --size medium --dtype bfloat16
   ```
   Add the results to `benchmarks/results/` and compare each with the last one of the same machine and settings, with
   `python -m benchmarks.speed compare OLD NEW`. On a machine that has none yet, measure the last release there too. If
   the numbers in the [speed report](../reports/speed.md) are out of date, replace them
2. Set the version in `pyproject.toml`, and change the heading `## Unreleased` of the changelog to the version and the
   date, as in `## 0.2.0 (YYYY-MM-DD)`
3. If you want to try the publishing first, run the Release workflow by hand from the Actions tab. It publishes the
   branch to TestPyPI, which takes each version only once
4. Merge the release commit into `main`, tag it with `v` and the version, for example `v0.2.0`, and push the tag

The Release workflow then runs the checks of the CI, checks that the tag is on `main` and matches `pyproject.toml` and
the changelog, builds the package and publishes it to PyPI.

## Set up once
- **PyPI and TestPyPI** list `release.yml` of this repository as a trusted publisher, for the GitHub environments `pypi`
  and `testpypi`. The environment `pypi` accepts deployments only from tags that match `v*`
- **GitHub Pages** has "GitHub Actions" as its source, in the settings of the repository. `docs.yml` then publishes the
  website of the docs with every push to `main`

The README on PyPI is the one of the release, and its links lead to `main`. So a page that a released README links to
can't just move: 0.3.0 links to `docs/architecture.md`, `docs/roadmap.md` and `CONTRIBUTING.md`, which therefore stay as
short notes that point to the new pages. Remove them once the README on PyPI no longer links to them.
