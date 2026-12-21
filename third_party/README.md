# Third-party components

These directories are vendored copies of the external dependencies the
launchers put on `PYTHONPATH`. They are unmodified except where noted, and
each keeps its own license file.

| Directory | Upstream | Commit | Local changes (included as they were in the training environment) | License |
|---|---|---|---|---|
| `Megatron-LM/` | https://github.com/NVIDIA/Megatron-LM | `6d3cdc2cf` (upstream `ff70b2488` plus two MuonS commits `e073424ba`, `6d3cdc2cf`) | +46/−12 uncommitted: `megatron/core/extensions/transformer_engine_spec_provider.py`, `megatron/core/transformer/experimental_attention_variant/absorbed_mla.py`, `megatron/core/transformer/multi_latent_attention.py`, `megatron/training/arguments.py` (FP8 MuonS argument validation and MuonS layer import guards) | BSD-3-Clause (`Megatron-LM/LICENSE`) |
| `Emerging-Optimizers/` | https://github.com/NVIDIA/Emerging-Optimizers | `26b578e` (v0.2.0 plus two MuonS commits) | +81/−16 uncommitted across 12 files (`typing_extensions.override` import compatibility; `MuonS` moved onto `OrthogonalizedOptimizer`) | Apache-2.0 (`Emerging-Optimizers/LICENSE`) |

Only the parts the launchers import are copied. For Megatron-LM: the
`megatron/` package, `tools/` (data preprocessing), `setup.py`,
`pyproject.toml`, and the `pretrain_gpt.py` entry point with its builder
modules; tests, docs, examples and docker files are left out. For
Emerging-Optimizers: the package and its top-level packaging and
configuration files.

`MEGATRON_ROOT` / `MEGATRON_PATH` and `EMERGING_OPTIMIZERS_ROOT` default to
these directories; set them to use another checkout. One Megatron-LM
component is compiled, `megatron.core.datasets.helpers_cpp`, which the
indexed-dataset loader imports when it has to build a dataset's index cache.
Build it in place with `pip install -e third_party/Megatron-LM --no-deps`
(or point `MEGATRON_ROOT` at an installed checkout); reading existing indexed
datasets and running the unit tests do not need it.

MagiAttention (https://github.com/SandAI-org/MagiAttention, commit
`36edcce`, Apache-2.0) is not vendored: it is an optional attention backend
(`DIFFAR_ATTENTION_BACKEND=magi`) that compiles CUDA extensions at install
time. Install it separately and set `MAGI_ROOT` to use it.
