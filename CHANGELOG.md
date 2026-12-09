# Changelog

Notable changes to NEUBAU. Versions follow [semantic versioning](https://semver.org/); while the
version is below 1.0, minor versions may change the public API and the save format.

## 0.1.0 (2026-12-09)

First public release.

- Graph runtime: `Network` built from named nodes and explicit port connections, as a `torch.nn.Module`.
- Node types for dense, convolutional, attention, transformer, mixture-of-experts and population models.
- Builders and model factories, including `build_default_lm`, `build_moe_lm` and `build_population_lm`.
- Persistence of nodes, networks and multi-network checkpoints with shared state, content-derived state IDs,
  bounded state history and format markers (`neubau.node.v1` and others).
- Terminal visualization of network structure and saved parts.
- Supports Python 3.12, 3.13 and 3.14.

The package was developed as `baukasten_core` before this release and renamed to `neubau` for it.
Files saved under the old name do not load.
