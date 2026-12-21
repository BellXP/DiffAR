"""Megatron frontend for DiffAR.

Importing the package registers the safetensors checkpoint backend (`hf_checkpoint.install()`), so
every script that imports `megatron_diffar` can load checkpoints exported with
`tools/export_safetensors.py` through the stock `--ckpt-format torch_dist --auto-detect-ckpt-format`.
"""

from .hf_checkpoint import install as _install_hf_checkpoint

_install_hf_checkpoint()
