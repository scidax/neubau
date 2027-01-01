# Architecture
For everyone who wants to change neubau or to know exactly how it works. To use it, the
[guides](../guides/getting_started/index.md) are enough.

**How neubau is built**

| Page | Answers |
|---|---|
| [Principles](principles.md) | What does neubau value, why, and how does the code follow it? |
| [Structure of the repo](structure.md) | What is where, and why? What happens when a network runs, is saved and is loaded? |
| [Core concepts](core_concepts/index.md) | How does every part work inside, and why is it implemented that way? |

**Change it**

| Page | Answers |
|---|---|
| [Working with the repo](contributing/development.md) | How do I set it up, add a node type, a layer option or a run setting? |
| [Tests](contributing/tests.md) | Which test does my change need, and how do I run them? |
| [Releases](contributing/releases.md) | How is a new version published? |

**Reports**

| Page | Answers |
|---|---|
| [Speed](reports/speed.md) | What does the graph cost next to plain PyTorch? Which attention kernel is the fastest? How fast does it generate? |
| [Published models](reports/published_models.md) | Do GPT-2, Llama and the others compute what Transformers computes, also with quantised weights? |
| [Transformations](reports/transformations.md) | How far does each change of a trained model move its outputs, and what does a repair recover? |
| [Several devices](reports/several_devices.md) | Do sharded weights and placed experts compute the same, and where was that tested? |
