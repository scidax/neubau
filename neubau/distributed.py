from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast
import contextlib
import os
import warnings

import torch

from neubau.network import Network
from neubau.node_types import BaseNode, SparseTopKMoELayerNode
from neubau.node_types.base_node import _device_exists, _note_device_change
from neubau.node_types.lora import LoRANode, _attached_adapters
from neubau.utils import walk_child_nodes

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import MixedPrecisionPolicy


def spread_experts(network: Network, devices: Sequence[torch.device | str]) -> None:
    """Spread the experts of every sparse mixture of ``network`` evenly over ``devices``, in order.

    Expert ``i`` of a mixture of ``n`` experts goes to ``devices[i * len(devices) // n]``, so each
    device holds a contiguous share of each mixture (see
    :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`). The mixtures may be child
    nodes, such as those of encoder layers, and nodes of composite nodes. The rest of the network
    stays on its device, which its inputs must be on. Every device is checked before any expert
    moves, also one that no mixture has enough experts to use. A sharded network (see
    :func:`shard_network`) is refused: FSDP holds its experts' weights.
    """

    if _is_sharded(network):
        raise ValueError(
            f"Network '{network.name}' is sharded, and the experts of a sharded network cannot be placed on "
            "devices of their own (see shard_network)"
        )
    if isinstance(devices, (str, torch.device)) or not devices:
        raise ValueError(f"devices must be a non-empty sequence of devices, got {devices!r}")
    try:
        targets = [torch.device(device) for device in devices]
    except RuntimeError as error:
        raise ValueError(f"devices must be a non-empty sequence of devices, got {devices!r}") from error
    missing = sorted({str(target) for target in targets if not _device_exists(target)})
    if missing:
        raise ValueError(f"spread_experts cannot place experts on {', '.join(missing)}, which this machine lacks")
    mixtures = {
        id(visit.node): visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    }
    for mixture in mixtures.values():
        num_experts = len(mixture.expert_nodes)
        mixture.place_experts([devices[index * len(devices) // num_experts] for index in range(num_experts)])


def _is_sharded(network: Network) -> bool:
    """Return whether :func:`shard_network` sharded ``network``, whose modules must then stay as they are."""

    if network._node_runners:
        return True
    if not torch.distributed.is_available():
        return False
    from torch.distributed.fsdp import FSDPModule

    return isinstance(network, FSDPModule)


class _NodeUnit(torch.nn.Module):
    """The weights of one node of a sharded network, which FSDP gathers around each call of the node.

    The network calls the unit in place of the node (see :func:`shard_network`), so FSDP's hooks
    run around the node's whole computation, whichever of its modules it calls and whichever
    weights it reads directly.
    """

    def __init__(self, node: BaseNode, modules: list[torch.nn.Module]) -> None:
        """Hold ``modules``, the node's weights, and call ``node`` in :meth:`forward`."""

        super().__init__()
        self.node = node
        self.weights = torch.nn.ModuleList(modules)

    def forward(self, *args: Any) -> Any:
        """Call the node."""

        return self.node(*args)


def shard_network(
    network: Network,
    mesh: DeviceMesh | None = None,
    *,
    reshard_after_forward: bool = True,
    mp_policy: MixedPrecisionPolicy | None = None,
) -> Network:
    """Shard the weights of ``network`` across the processes of ``mesh`` with FSDP, node by node.

    Every process calls this on the same network, after ``torch.distributed.init_process_group``
    and, on GPUs, ``torch.cuda.set_device``; the weights move to the device of ``mesh`` (by
    default a one-dimensional mesh over all processes, see ``torch.distributed.fsdp.fully_shard``).
    Each node of the network, with its child nodes, becomes one FSDP unit: it holds a shard of its
    weights, gathers them for each of its calls and, with ``reshard_after_forward``, frees them
    afterwards and gathers them again for backward, which reduce-scatters the gradients. Weights
    that several nodes use, such as a token embedding tied to the output head, are sharded with
    the network as a whole and gathered for its whole forward pass. A layer that computes with
    another layer's attention and norms (``shared_layer``) holds that layer as a child node, so
    the two are one unit, unless the network runs the shared layer as a node too. The network is
    sharded in place (its class becomes FSDP's subclass of :class:`~neubau.network.Network`) and
    returned.

    Call the network itself, not its ``forward``, and build the optimiser after sharding. Each
    process feeds its own batch; the gradients are averaged over the processes, as with
    ``DistributedDataParallel``. Since a mixture's experts get other tokens on each process, every
    process reduces every weight: a weight that a step uses on no process, such as an expert
    without tokens, gets a zero gradient rather than none (this needs
    ``FSDPModule.set_reduce_scatter_unused_params``, which older PyTorch versions lack; networks
    without sparse mixtures shard without it). Save the network or its nodes inside
    :func:`gathered_weights`, and the optimiser's state with :func:`save_optimizer_state`.
    Key-value caches made after sharding run the network's nodes as the network does (see
    :class:`~neubau.generation.KVCache`). To load into a sharded network, load the network on
    every process (on the CPU, for a model larger than one device) and shard it. Experts placed
    on devices of their own (:meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`)
    cannot be sharded, nor can a network with low-rank adapters
    (:func:`~neubau.lora.add_lora_adapters`), whose factors a layer reads from a node that is
    never called: fold them in and take them out first. The network's nodes must not change
    afterwards.
    """

    # Validate inputs
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        raise ValueError("shard_network needs an initialised process group (torch.distributed.init_process_group)")
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard, register_fsdp_forward_method

    if isinstance(network, FSDPModule):
        raise ValueError(f"Network '{network.name}' is sharded already")
    if network.execution_order is None:
        raise ValueError(f"Network '{network.name}': link nodes before sharding")
    nodes = [visit.node for visit in walk_child_nodes(network.nodes.values())]
    placing = sorted({node.name for node in nodes if node.placed_child_nodes()})
    if placing:
        raise ValueError(
            f"Network '{network.name}': {placing} placed child nodes on devices of their own, which "
            "cannot be sharded; return them first, such as with place_experts(None)"
        )
    # An adapter node is never called, so FSDP would not gather its factors for the layer that reads them
    adapted = sorted({node.name for node in nodes if isinstance(node, LoRANode) or _attached_adapters(node)})
    if adapted:
        raise ValueError(
            f"Network '{network.name}': {adapted} hold or use low-rank adapters, which cannot be sharded; fold "
            "them in (merge_lora_adapters) and take them out (remove_lora_adapters) first"
        )
    # A mixture uses other experts on each process, so each process must reduce every weight
    unused_weights = hasattr(FSDPModule, "set_reduce_scatter_unused_params")
    if not unused_weights and any(isinstance(node, SparseTopKMoELayerNode) for node in nodes):
        raise ValueError(
            f"Network '{network.name}' has sparse mixtures, whose sharding needs "
            f"FSDPModule.set_reduce_scatter_unused_params, which PyTorch {torch.__version__} lacks"
        )

    # Each node's weights: the modules of the node and its child nodes. A module that holds a
    # weight that other nodes use too stays with the network.
    models_of: dict[str, list[torch.nn.Module]] = {}
    users: dict[int, set[str]] = {}
    for key, node in sorted(network.nodes.items()):
        models: dict[int, torch.nn.Module] = {}
        for visit in walk_child_nodes([node]):
            model = getattr(visit.node, "model", None)
            if model is not None:
                models.setdefault(id(model), model)
        models_of[key] = list(models.values())
        for model in models_of[key]:
            for parameter in model.parameters():
                users.setdefault(id(parameter), set()).add(key)

    # Shard the units, then the network over the remaining weights
    policy = MixedPrecisionPolicy() if mp_policy is None else mp_policy
    units: dict[str, _NodeUnit] = {}
    for key, node_models in models_of.items():
        own = [
            model
            for model in node_models
            if any(True for _ in model.parameters()) and all(len(users[id(p)]) == 1 for p in model.parameters())
        ]
        if own:
            units[key] = _NodeUnit(network.nodes[key], own)
            fully_shard(units[key], mesh=mesh, reshard_after_forward=reshard_after_forward, mp_policy=policy)
    unit_parameters = {parameter for unit in units.values() for parameter in unit.parameters()}
    fully_shard(
        network,
        mesh=mesh,
        reshard_after_forward=reshard_after_forward,
        mp_policy=policy,
        ignored_params=unit_parameters,
    )
    if unused_weights:
        for sharded in (network, *units.values()):
            cast(FSDPModule, sharded).set_reduce_scatter_unused_params(True)
    network._node_runners = units
    # A key-value cache's network runs the network's nodes inside this method (see KVCache)
    register_fsdp_forward_method(network, "_call_as_root")
    # The weights moved to the mesh's device
    _note_device_change()
    return network


@contextlib.contextmanager
def gathered_weights(network: Network) -> Iterator[Network]:
    """Give every node of a sharded ``network`` its full weights while the context lasts.

    Every process enters it, since each weight is gathered from all of them, in the same order.
    Inside, the nodes hold plain tensors, so the network and its nodes save as an unsharded
    network does (``network.save``, ``Node.save``) and report their state IDs; save on one process.
    On exit the network holds its shards again; changes to the gathered weights are not kept, and
    the network must not run inside. A network that is not sharded is left as it is.
    """

    if not torch.distributed.is_available():
        yield network
        return
    from torch.distributed.tensor import DTensor

    # Gather each weight once, so that weights tied across modules stay tied
    swapped: list[tuple[torch.nn.Module, str, torch.nn.Parameter]] = []
    gathered: dict[int, torch.nn.Parameter] = {}
    try:
        with torch.no_grad():
            for module in network.modules():
                for name, parameter in list(module._parameters.items()):
                    if not isinstance(parameter, DTensor):
                        continue
                    full = gathered.get(id(parameter))
                    if full is None:
                        full = torch.nn.Parameter(
                            parameter.full_tensor().clone(), requires_grad=parameter.requires_grad
                        )
                        gathered[id(parameter)] = full
                    module._parameters[name] = full
                    swapped.append((module, name, parameter))
        # The weight digests follow the gathered tensors by their storage (see neubau.persistence)
        yield network
    finally:
        for module, name, parameter in swapped:
            module._parameters[name] = parameter


def save_optimizer_state(network: Network, optimizer: torch.optim.Optimizer, path: str | os.PathLike[str]) -> None:
    """Save the state of ``optimizer``, which trains weights of ``network``, in the directory ``path``.

    The state, such as Adam's step counts and moments, and the settings of each parameter group,
    such as the learning rate, is keyed by the names of the network's weights
    (``network.named_parameters()``), which sharding leaves as they are. Every process of a
    sharded network (see :func:`shard_network`) calls this after the same steps, and each writes
    its shards of the state with ``torch.distributed.checkpoint``, which gathers nothing; an
    unsharded network in one process saves the same way. :func:`load_optimizer_state` loads the
    state into the optimiser of the same network on any number of processes, sharded or not. Save
    the weights alongside, inside :func:`gathered_weights`; a learning-rate scheduler's state is
    small enough for ``torch.save``. The optimiser and the weights' gradients stay as they are; for
    an optimiser that has not stepped yet, the state saved is that of one step with zero gradients
    and a learning rate of zero (see ``torch.distributed.checkpoint.state_dict``).
    """

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

    _check_trains(network, optimizer, "save_optimizer_state")
    with _state_filled_in(optimizer, keep=False):
        state = {"optimizer": get_optimizer_state_dict(network, optimizer)}
        with _one_process_intended():
            dcp.save(state, checkpoint_id=os.fspath(path), no_dist=not _in_process_group())


def load_optimizer_state(network: Network, optimizer: torch.optim.Optimizer, path: str | os.PathLike[str]) -> None:
    """Load into ``optimizer`` the state that :func:`save_optimizer_state` saved in the directory ``path``.

    ``optimizer`` trains the weights of ``network``, under the names they were saved with, on as
    many processes as it likes: build it over the network's parameters after sharding, and call
    this on every process. Each reads the shards of the state that its weights need. The state
    replaces the optimiser's settings, such as its learning rate, with the saved ones. An optimiser
    without state takes one step first, with zero gradients and a learning rate of zero (see
    ``torch.distributed.checkpoint.state_dict``), which leaves the weights as they are. The weights'
    gradients stay as they are, and a load that fails leaves an optimiser without state without it.
    """

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict

    _check_trains(network, optimizer, "load_optimizer_state")
    with _state_filled_in(optimizer, keep=True):
        state = {"optimizer": get_optimizer_state_dict(network, optimizer)}
        with _one_process_intended():
            dcp.load(state, checkpoint_id=os.fspath(path), no_dist=not _in_process_group())
        set_optimizer_state_dict(network, optimizer, state["optimizer"])


@contextlib.contextmanager
def _state_filled_in(optimizer: torch.optim.Optimizer, *, keep: bool) -> Iterator[None]:
    """Let ``torch.distributed.checkpoint`` fill in the state of ``optimizer``, and keep its weights' gradients.

    ``get_optimizer_state_dict`` gives an optimiser without state its state by a step with zero
    gradients, but skips that step while a weight holds a gradient, which leaves no state to save or
    load into. The gradients are set aside meanwhile and put back on exit. An optimiser that had no
    state loses the state filled in on exit, and with ``keep`` only when the block raises.
    """

    weights = [weight for group in optimizer.param_groups for weight in group["params"]]
    gradients = [weight.grad for weight in weights]
    had_state = bool(optimizer.state)
    for weight in weights:
        weight.grad = None
    try:
        yield
    except BaseException:
        if not had_state:
            optimizer.state.clear()
        raise
    else:
        if not had_state and not keep:
            optimizer.state.clear()
    finally:
        for weight, gradient in zip(weights, gradients, strict=True):
            weight.grad = gradient


@contextlib.contextmanager
def _one_process_intended() -> Iterator[None]:
    """Silence ``torch.distributed.checkpoint``'s warning that it assumes one process without a process group."""

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torch.distributed is disabled, unavailable or uninitialized")
        yield


def _in_process_group() -> bool:
    """Return whether this process belongs to an initialised process group."""

    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _check_trains(network: Network, optimizer: torch.optim.Optimizer, operation: str) -> None:
    """Raise ``ValueError`` unless ``optimizer`` trains only weights of ``network``."""

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(f"{operation} needs a torch.optim.Optimizer, got {type(optimizer).__name__}")
    weights = {id(parameter) for parameter in network.parameters()}
    foreign = sum(id(parameter) not in weights for group in optimizer.param_groups for parameter in group["params"])
    if foreign:
        raise ValueError(
            f"{operation}: the optimiser trains {foreign} weights that network '{network.name}' does not hold; "
            "build it over the network's parameters, after sharding"
        )


__all__ = ["gathered_weights", "load_optimizer_state", "save_optimizer_state", "shard_network", "spread_experts"]
