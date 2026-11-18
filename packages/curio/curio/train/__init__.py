"""Training infrastructure shared by every learned dynamics model (MLP, graph model, ...).

`features` builds and normalises model inputs; `trainer` holds the training loop, the
multi-step loss with input noise, validation and the checkpoint format. Import submodules
directly (this package imports nothing eagerly, so `curio.models` can depend on `features`
without a cycle through `trainer`).
"""
