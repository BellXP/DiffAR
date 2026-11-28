#!/usr/bin/env bash
# MDLM-1B pretraining — cloud cluster task package (R12 diffusion baseline).
#
# Param/recipe matched to the paper's 1B runs (verified from iter_47684 checkpoints):
#   19 layers (E19 + D0, MDLM mode), hidden 2048, ffn 5504, heads 16, tied embeddings
#   data: fineweb_edu_100b_llama (indexed) = 100.0B tokens
#   GBS 1024, mbs 16, seq 2048, 47684 iters, LR 3e-4 cosine, warmup 477, wd 0.1
#   original runs: world_size 64 GPUs (8 nodes x 8), ~6.6e20 FLOPs (gpt_1b record)
#   => expect ~2.5-3.5 days on 64 GPUs at 30-50% MFU
#
# Prereqs (cloud side):
#   1. sync this repo (comp-block-diffusion) — MDLM patch is self-contained:
#      model.py (mdlm_no_decoder config + forward branch), pretrain_e2d2_ar.py
#      (--e2d2-mdlm-no-decoder arg). Local smoke passed (30 iters, loss 10.7->4.1).
#   2. data present at $DATA_PATH (indexed .bin/.idx prefix).
#   3. venv with megatron-core + transformer_engine + flash-attn.
#
# Launch (SLURM 8x8):  sbatch this script; torchrun reads SLURM_* envs.
# Launch (interactive multi-node): set MASTER_ADDR/MASTER_ADDR rendezvous, then
#   torchrun --nnodes 8 --nproc_per_node 8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 ...
set -euo pipefail
export NUM_NODES=${NUM_NODES:-8}
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-29500}
# Static rendezvous (--master_addr/--master_port): every node's agent must join
# with its own node rank; the platform exports NODE_RANK per pod. All agents
# defaulting to rank 0 would register only ranks 0..7 of the world and hang.
NODE_RANK="${NODE_RANK:-0}"
if ! [[ "${NODE_RANK}" =~ ^[0-9]+$ ]] || [[ "${NODE_RANK}" -ge "${NUM_NODES}" ]]; then
    echo "Invalid NODE_RANK=${NODE_RANK}; expected integer in [0, $((NUM_NODES - 1))]." >&2
    exit 2
fi

REPO="${REPO:-}"          # repo checkout
: "${REPO:?Set REPO to the DiffAR repository checkout (see README Path mapping)}"
DATA_PATH="${DATA_PATH:-}"
: "${DATA_PATH:?Set DATA_PATH to the indexed FineWeb-Edu 100B dataset prefix (see README Path mapping)}"
TOK="${TOK:-${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README Path mapping)}}"
SAVE="${SAVE:-${REPO}/out/mdlm_1b_fineweb100b/checkpoints}"
CACHE="${CACHE:-${REPO}/out/mdlm_1b_fineweb100b/data_cache}"
PYTHON="${PYTHON:-}"
[[ -n "${PYTHON}" ]] || PYTHON="${VENV_ROOT:-${VENV_PATH:?Set PYTHON, VENV_ROOT or VENV_PATH to the Python interpreter (see README Path mapping)}}/bin/python"

MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${REPO}/third_party/Megatron-LM}}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
export PYTHONPATH="${MEGATRON_ROOT}:${REPO}:${PYTHONPATH:-}"
HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
export CUDA_DEVICE_MAX_CONNECTIONS=1
cd "${REPO}"

# --- Distributed rendezvous diagnostics + gloo interface pin -----------------
echo "DISTR: MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT} NODE_RANK=${NODE_RANK:-unset} NUM_NODES=${NUM_NODES} GPUS_PER_NODE=${GPUS_PER_NODE} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-unset}"

# gloo 的监听地址来源与 MASTER_ADDR 无关：ProcessGroupGloo 默认 device 用
# gethostname() → hosts/DNS 解析选地址；云节点模板常把 hostname 映射到 127.0.0.1，
# 于是 rank 向 store 广播 loopback，跨节点 connectFullMesh 全部 refused
# （症状：remote=[127.0.0.1]:xxxxx$N，且 local=[127.0.0.1]）。这里固定持有
# 172.16 地址的网卡；显式 export GLOO_SOCKET_IFNAME 优先。
if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
    GLOO_SOCKET_IFNAME="$(ip -o -4 addr show 2>/dev/null | awk '$4 ~ /^172\.16\./ {print $2; exit}' || true)"
    if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
        # 容器镜像可能没有 ip 命令：用 python 枚举接口（SIOCGIFCONF）
        GLOO_SOCKET_IFNAME="$(python3 - <<'PY' 2>/dev/null || true
import socket, fcntl, struct, array
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
buf = array.array('B', b'\0' * 4096)
size = struct.unpack('iL', fcntl.ioctl(s.fileno(), 0x8912, struct.pack('iL', 4096, buf.buffer_info()[0])))[0]
for i in range(0, size, 40):
    name = bytes(buf[i:i+16]).split(b'\0', 1)[0].decode()
    ip = socket.inet_ntoa(buf[i+20:i+24])
    if ip.startswith('172.16.'):
        print(name)
        break
PY
)"
    fi
    if [[ -n "${GLOO_SOCKET_IFNAME:-}" ]]; then
        export GLOO_SOCKET_IFNAME
        echo "GLOO_SOCKET_IFNAME auto-detected: ${GLOO_SOCKET_IFNAME}"
    else
        echo "WARN: no 172.16.x interface found (ip/python3 both unavailable or no match); GLOO_SOCKET_IFNAME left unset" >&2
    fi
fi

"${PYTHON}" -m torch.distributed.run \
  --nnodes "${NUM_NODES}" --nproc_per_node "${GPUS_PER_NODE}" --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
  megatron_e2d2/pretrain_e2d2_ar.py \
  --encoder-num-layers 19 --decoder-num-layers 0 --e2d2-mdlm-no-decoder \
  --e2d2-diff-block-size 128 --e2d2-mask-token-id 32000 \
  --e2d2-corruption-mode random_mask --e2d2-attention-backend flex \
  --e2d2-decoder-conditioning self_condition \
  --e2d2-clean-compression none --e2d2-clean-compression-rate 1 \
  --e2d2-clean-qformer-num-layers 1 \
  --e2d2-self-correction-loss-weight 0 --e2d2-correction-loss-mode all_ce \
  --e2d2-masked-loss-only --e2d2-data-format indexed \
  --e2d2-data-path "${DATA_PATH}" \
  --hidden-size 2048 --ffn-hidden-size 5504 --num-attention-heads 16 --kv-channels 128 \
  --seq-length 2048 --max-position-embeddings 2048 --position-embedding-type rope \
  --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6 \
  --disable-bias-linear --transformer-impl transformer_engine \
  --attention-backend auto --attention-dropout 0.0 --hidden-dropout 0.0 \
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --micro-batch-size 16 --global-batch-size 1024 \
  --train-iters 47684 --lr 3e-4 --min-lr 3e-5 --lr-decay-style cosine \
  --lr-decay-iters 47684 --lr-warmup-iters 477 \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0 \
  --bf16 --use-distributed-optimizer \
  --cross-entropy-loss-fusion --cross-entropy-fusion-impl native \
  --manual-gc --manual-gc-interval 100 --no-check-for-nan-in-loss-and-grad \
  --no-create-attention-mask-in-dataloader \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${TOK}" --trust-remote-code \
  --data-path "${DATA_PATH}" --split 98,2,0 --dataloader-type cyclic --num-workers 2 \
  --data-cache-path "${CACHE}" \
  --eval-interval 2500 --eval-iters 5 \
  --save-interval 5000 --save "${SAVE}" --log-interval 50 \
  --ckpt-format torch_dist --auto-detect-ckpt-format --distributed-timeout-minutes 60 \
  --distributed-backend nccl

# --- Post-pretraining task SFT (see scripts/run_sft_mdlm.sh) ------------------
# After pretraining finishes (iter_00047684 under SAVE above), fine-tune on task
# corpora with the same MDLM recipe (E19+D0 no-decoder, self_condition,
# random_mask, flex). LOAD defaults to out/mdlm_1b_fineweb100b/checkpoints and
# CKPT_STEP defaults to 47684; outputs land under out/sft_r12/<NAME>/checkpoints.
#   # chem_balance task SFT (5000 iters, LR 1e-5, GBS 32):
#   #   bash scripts/run_sft_mdlm.sh chem_balance
#   #   # override example: GPU=7 MASTER_PORT=6253 NAME=mdlm_chem_balance \
#   #   #   LOAD=out/mdlm_1b_fineweb100b/checkpoints CKPT_STEP=47684 \
#   #   #   bash scripts/run_sft_mdlm.sh chem_balance
#   # dna_design task SFT:
#   #   bash scripts/run_sft_mdlm.sh dna_design
#   #   # override example: GPU=7 MASTER_PORT=6254 NAME=mdlm_dna_design \
#   #   #   LOAD=out/mdlm_1b_fineweb100b/checkpoints CKPT_STEP=47684 \
#   #   #   bash scripts/run_sft_mdlm.sh dna_design
# The save dir is always inside out/sft_r12 and is refused if it equals LOAD
# (pretrained checkpoints stay read-only). Needs out/sft_r12/data/<task>_llama_text_document.{bin,idx}
# from scripts/prep_probe_sft_data.sh.
