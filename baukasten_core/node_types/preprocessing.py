from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from baukasten_core.node_types.base_node import Node


class PreprocessingNode(Node):
    """A stateless preprocessing pipeline over tensors."""

    def __init__(self, name: str, steps: list[Callable[[Tensor], Tensor]] | None = None) -> None:
        """Create a preprocessing node from optional transform steps."""

        super().__init__(name=name)
        self.type = "preprocessing_node"
        self.steps = list(steps or [])

    def add_step(self, step: Callable[[Tensor], Tensor]) -> None:
        """Append one preprocessing step."""

        self.steps.append(step)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply all preprocessing steps in order."""

        for step in self.steps:
            x = step(x)
        return (x,)


__all__ = ["PreprocessingNode"]
