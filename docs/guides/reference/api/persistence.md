# Saving and loading
[Save and load](../../getting_started/save_and_load.md) shows them in use, and
[training history](../../advanced/training_history.md) the last part. `Network.save` and `Node.save` call the functions
below.

## Checkpoints
```{eval-rst}
.. autofunction:: neubau.persistence.save_checkpoint
.. autofunction:: neubau.persistence.load_checkpoint

.. autoclass:: neubau.persistence.LoadedCheckpoint
```

## Networks and nodes
```{eval-rst}
.. autofunction:: neubau.persistence.save_network
.. autofunction:: neubau.persistence.load_network
.. autofunction:: neubau.persistence.save_node
.. autofunction:: neubau.persistence.load_node
```

## Training history
```{eval-rst}
.. autofunction:: neubau.persistence.load_node_history
.. autofunction:: neubau.persistence.node_lineage

.. autoclass:: neubau.history.NodeHistory

.. autoclass:: neubau.history.TrainingRecord

.. autoclass:: neubau.history.StateRef

.. autofunction:: neubau.history.record_training
.. autofunction:: neubau.history.merge_records
```

## State IDs, specifications and folders
```{eval-rst}
.. autofunction:: neubau.persistence.compute_node_state_id
.. autofunction:: neubau.persistence.compute_network_state_id
.. autofunction:: neubau.persistence.build_node_spec
.. autofunction:: neubau.persistence.build_network_spec
.. autofunction:: neubau.persistence.nodes_dir
.. autofunction:: neubau.persistence.networks_dir
.. autofunction:: neubau.persistence.checkpoints_dir
.. autofunction:: neubau.persistence.node_part_dir
.. autofunction:: neubau.persistence.node_weights_file
.. autofunction:: neubau.persistence.network_part_dir
.. autofunction:: neubau.persistence.checkpoint_part_dir
```

## Where the files go
```{eval-rst}
.. autoclass:: neubau.persistence.PersistenceBackend
```
