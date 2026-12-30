# Tests
Which kinds of tests there are, which one your change needs and how to run them.

- [The kinds of tests](#the-kinds-of-tests)
- [Write a test](#write-a-test)
- [Tests that need more than a CPU](#tests-that-need-more-than-a-cpu)
- [What the CI runs](#what-the-ci-runs)

## The kinds of tests
| Kind | What it shows | Where |
|---|---|---|
| Unit | One part does what it says and refuses what it can't do | `tests/unit/` |
| Integration | A whole workflow of a user works: build, train, save, load, generate | `tests/integration/` |
| Comparison | A model computes what Transformers' model computes | `test_gpt2_transformers.py`, `test_llama_transformers.py` in `tests/integration/` |
| Examples | The code in the README and the guides runs and prints what's written there | `tests/unit/test_docs_examples.py` |
| Several processes | Sharded networks compute, train and save as unsharded ones | `tests/unit/test_sharding.py` |

`poetry run pytest` runs them all. The ones that need a CUDA device, two of them or Transformers are skipped where these
are missing.

## Write a test
- Add or change a test whenever behaviour changes. Look for one of the same part first and extend it
- **For a feature that promises equal results**, compare it with the plain way: the cached step with the whole sequence,
  the packed row with each document alone. Use `torch.equal` where the results have to be the same to the bit and
  `torch.allclose` elsewhere
- **For an error**, check that the message names the node and what to change
- **For something that is saved**, load it again and compare the outputs, and the state ID if it should stay the same
- **For a bug**, write the test before the fix and see it fail
- Use small random data with the shapes of real data, a seed, and `tmp_path` for files
- Mark a test that takes more than 10 seconds with `@pytest.mark.slow`
- Put larger features into an integration test that does what a user would do

## Tests that need more than a CPU
**A CUDA device.** Kernels, placed experts and CUDA graphs only run on one. Run the whole suite on such a machine when you
change code for GPUs.

**Two CUDA devices.** `tests/unit/test_sharding.py` then runs its tests of two processes with NCCL too, compiled by
Inductor. Elsewhere they run with gloo on two CPU processes. If these hang on a Mac, its firewall may hold the
connection: `GLOO_SOCKET_IFNAME=lo0` keeps it on the machine.

**Transformers.** It's no dependency of neubau, not even for the development. To run the comparisons, install it into the
environment. They build small models with random weights and download nothing:
```bash
poetry run pip install transformers
```
```bash
poetry run pytest tests/integration/test_gpt2_transformers.py tests/integration/test_llama_transformers.py
```

## What the CI runs
`.github/workflows/ci.yml` runs for every push and pull request:

| Job | What it checks |
|---|---|
| `checks` | The linter, the formatting, the types and the tests on Python 3.12, 3.13 and 3.14 |
| `oldest-versions` | The tests with the oldest PyTorch and NumPy that `pyproject.toml` allows, on Python 3.12. When you raise these bounds, raise the versions in this job too |
| `transformers` | The comparisons with Transformers |
| `package` | The wheel and the sdist build, pass `twine check`, and `neubau` can be imported from the installed wheel |

`.github/workflows/docs.yml` builds the website of the docs, where every warning is an error.
