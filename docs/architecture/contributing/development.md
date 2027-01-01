# Working with the repo
How to set up the development and make the most common changes, step by step. What a pull request needs is in
[Contributing](../../CONTRIBUTING.md), where everything is in the [structure of the repo](../structure.md).

- [Set up](#set-up)
- [Everyday commands](#everyday-commands)
- [Add a node type](#add-a-node-type)
- [Add a layer option](#add-a-layer-option)
- [Add a run setting](#add-a-run-setting)
- [Add a published model](#add-a-published-model)
- [Write docs](#write-docs)

## Set up
You need Python 3.12, 3.13 or 3.14 and [Poetry](https://python-poetry.org/):
```bash
git clone https://github.com/scidax/neubau.git && cd neubau
```
```bash
poetry install
```
This installs neubau itself in editable mode, so your changes take effect at once, and ruff, pytest and mypy. Two groups
of packages are optional:

| Group | For | Command |
|---|---|---|
| `examples` | The MNIST example, which needs TorchVision | `poetry install --with examples` |
| `docs` | Building the website of the docs | `poetry install --with docs` |

`git config blame.ignoreRevsFile .git-blame-ignore-revs` makes `git blame` skip the commits that only changed the
formatting. GitHub skips them on its own.

## Everyday commands
| What | Command |
|---|---|
| Check the style | `poetry run ruff check .` |
| Check the formatting | `poetry run ruff format --check .` |
| Check the types | `poetry run mypy` |
| Run all tests | `poetry run pytest` |
| Run the tests of one part | `poetry run pytest tests/unit/test_lora.py` |
| Measure the test coverage, the number of the README's badge | `poetry run pytest --cov` |
| Run the examples of the README and the guides | `poetry run pytest tests/unit/test_docs_examples.py` |
| Build the website of the docs | `poetry run python -m sphinx -W --keep-going -b html docs docs/_build/html` |

The first four are what the CI runs.

## Add a node type
Is it a new type? A layer that differs in one choice from an existing one is better an
[option](#add-a-layer-option) of it, and a computation without weights that only you need is a
[function node](../../guides/getting_started/custom_nodes.md#a-node-from-a-function). Otherwise, in the module of
`neubau/node_types/` that fits best:
1. Write a constructor with typed arguments that calls `super().__init__` and sets a stable `type` string
2. If the node has weights, assign its module to `self.model` and set `self.trainable = True`
3. If it changes or checks shapes, override `configure_from_schema`, or `configure_from_schemas` for several inputs. Raise
   a `ValueError` with the actual and the expected shape
4. Let `__call__` return a tuple with one value per output port
5. Return the constructor's arguments from `to_persisted_config`, as values that JSON can hold
6. Build the node again in `from_persisted_config`, or in `from_persisted_storage` if it needs its child nodes
7. If it holds other nodes, return them from `child_nodes`, always in the same order, and say with
   `include_own_parameters_with_children` whether it has weights besides theirs
8. If it maps an input along the last dimension only, as a norm or a linear layer does, return the port from
   `per_position_inputs`, so that [`outputs_at`](../core_concepts/networks.md#outputs-at-chosen-positions) computes it at
   the chosen positions only
9. Export it from `neubau/node_types/__init__.py` and `neubau/__init__.py`, and add it to the
   [reference of the nodes](../../guides/reference/api/nodes.md)
10. Test the shapes and the errors in `tests/unit/`, and a run in a network with saving and loading in
   `tests/integration/`

Saved files name the class by its module and name, so both have to stay importable. A node around a plain function needs
the function registered with `register_callable`. [Nodes](../core_concepts/nodes.md) explains the contract in
detail.

## Add a layer option
Options of `EncoderLayer` and `CausalEncoderLayer` serve the builders, the factories, the cache and the published models
at once. A new one has to leave all layers as they are that don't use it:
1. Add it with a default that computes what the layer computed before, to the layers in `transformer_blocks.py` and to
   `LayerOptions` in `layer_modules.py`, from which the builders take it
2. Save it in `_layer_options_config` only where it differs from the default, so existing layers keep their state IDs
3. Add its name to `LAYER_OPTIONS` in `persistence/requirements.py`. Older versions then refuse the layer instead of
   loading it without the option
4. Check that all paths know it: both padding sides, the key-value cache, packed documents and flex attention. The ones
   that can't have to refuse it
5. Add a field to `ModelFactorySpec` that enters the fingerprint only when it's set

## Add a run setting
A [run setting](../core_concepts/run_settings.md) changes how a node computes and not what:
1. Name it in `RUN_SETTING_NAMES` in `run_settings.py` and check its values in `validate_run_setting`
2. List it with its default in `RUN_SETTINGS` of every node type that takes it, and make it a property with
   `base_node.run_setting`
3. Test that the outputs stay the same, that two networks can run a shared node with different values, and that saving
   and loading keeps it
4. Describe it in the [reference of the run settings](../../guides/reference/run_settings.md)

## Add a published model
If its layers are Llama's with different choices, `factories/llama.py` only needs to know them:
1. Write a `build_..._lm` that takes the values of the model's configuration in Transformers and turns them into a
   `ModelFactorySpec`. Refuse values that the layers don't compute
2. Extend the map of the weight names if the model has names of its own
3. Compare it with Transformers' model in `tests/integration/test_llama_transformers.py`, with small random weights, for
   all options that change the result
4. Add it to [published models](../../guides/getting_started/published_models.md) and to the
   [map of the weights](../core_concepts/factories.md#published-weights)

## Write docs
- The [guides](../../guides/getting_started/index.md) are for users and start from what they want to do. How something
  works inside belongs into `docs/architecture`, what's planned into `docs/planning`
- The examples run. `tests/unit/test_docs_examples.py` runs all ```` ```python ```` blocks of a guide in their order, as
  one program, and compares the output with a ```` ```text ```` block right after a block. A block that can't run, for
  example because it needs a GPU, is marked ```` ```python no-run ````
- The blocks of the [README](../../../README.md) run one by one, so each needs its own imports. Its links have to be
  absolute, since PyPI shows it without the repo
- Link a new page in the `index.md` of its folder, the navigation of the website follows these links
- The pages of the [reference](../../guides/reference/index.md) on classes and functions come from the docstrings. A new
  public name only needs a line on its page in `docs/guides/reference/api/`
- Reports have the newest results only, with their hardware, versions and date. They replace older ones and are no log
- Write plainly, with short sentences and British spelling. Names in the code keep theirs
- Write neubau and neubau-lm in lower case, also at the start of a sentence
- The look of the website is in `docs/resources/style.css`, beside the logos and the drawing of the front page. neubau-lm
  has the same style with another colour, so change both together

The docs are also a website with a search, built by [Sphinx](https://www.sphinx-doc.org). To look at your changes, build
it on your machine:
```bash
poetry install --with docs
```
```bash
poetry run python -m sphinx -W --keep-going -b html docs docs/_build/html
```
```bash
poetry run python -m http.server --directory docs/_build/html
```
Then open `http://localhost:8000` in a browser. `-W` turns every warning into an error, for example a link to a page that
doesn't exist. `.github/workflows/docs.yml` builds the website for every pull request and publishes the one of `main` on
[GitHub Pages](https://scidax.github.io/neubau/).
