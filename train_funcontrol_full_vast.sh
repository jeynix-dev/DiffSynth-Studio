#!/usr/bin/env bash
# =============================================================================
#  Wan2.2-Fun-5B-Control -> VIDEO REFINER (degraded -> clean, paired)  [vast.ai]
#  FULL DiT fine-tune of the PRETRAINED Fun-Control tract (dit.in_dim=148).
#  The degraded clip (control_video/) is VAE-encoded and concatenated to the
#  noisy latent; the model learns to reconstruct the clean clip (video/).
#
#  Run inside tmux:  tmux new -s t 'bash /workspace/DiffSynth-Studio/train_funcontrol_full_vast.sh'
#
#  Dataset layout under /workspace/data (upload it yourself):
#     <root>/video/xxx.mp4          clean target
#     <root>/control_video/xxx.mp4  degraded (same filename)
#     <root>/metadata.csv           columns: video,control_video,prompt
#
#  Settings mirror train_funcontrol_lora_vast.sh (same data/res/schedule) so the
#  full-DiT result is directly comparable to the LoRA run. Only mode + LR differ.
# =============================================================================
set -e

REPO="/workspace/DiffSynth-Studio"
MODELS="/workspace/models"
OUTPUT="/workspace/output/Wan2.2-Fun-5B-Control_Refiner_FULL"

# ---- resolution / clip length (720p native; 704 & 1280 divisible by 32) ----
HEIGHT=704
WIDTH=1280
NUM_FRAMES=41

# ---- training settings (FULL DiT) ----
LR=1e-5                 # full DiT standard; LoRA used 1e-4
DATASET_REPEAT=2        # same as LoRA run -> fair comparison
NUM_EPOCHS=5
# NOTE: no --save_steps -> DiffSynth saves exactly ONCE PER EPOCH (runner.py).
# Compare epoch-1..5 vs the LoRA epochs on the SAME held-out clips.

# ---- noise range: Fun-Control trains the FULL range (control at every step) ----
MINB=0.0
MAXB=1.0

# ---- VRAM safety for full 5B fine-tune. Set to 1 if you hit OOM. ----
GC_OFFLOAD=0            # 1 -> offload gradient-checkpoint activations to CPU
ADAM8BIT=0             # 1 -> bitsandbytes 8-bit Adam (cuts optimizer VRAM ~4x)

cd "$REPO" || { echo "[ERROR] $REPO missing"; exit 1; }
[ -f /workspace/venv/bin/activate ] && source /workspace/venv/bin/activate

echo "=== code @ $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD) ==="

# ---- attention backend (informational) ----
python - <<'PY'
def has(m):
    import importlib
    try: importlib.import_module(m); return True
    except Exception: return False
fa3, fa2, sage = has("flash_attn_interface"), has("flash_attn"), has("sageattention")
print("[attention] fa3=%s fa2=%s sage=%s -> ACTIVE: %s" % (
    fa3, fa2, sage,
    "FlashAttention3 (exact)" if fa3 else "FlashAttention2 (exact)" if fa2
    else "SageAttention (QUANTIZED - quality risk!)" if sage else "torch SDPA (exact)"))
PY

# ---- resolve model files (downloaded by the on-start script) ----
DIT=$(ls "$MODELS"/*Fun-5B-Control*.safetensors "$MODELS"/diffusion_pytorch_model.safetensors 2>/dev/null | head -1)
T5=$(ls "$MODELS"/*umt5*fp8*.safetensors 2>/dev/null | head -1)
VAE=$(ls "$MODELS"/Wan2.2_VAE*.pth "$MODELS"/*VAE*.pth "$MODELS"/*VAE*.safetensors 2>/dev/null | head -1)
METADATA=$(find /workspace/data -name 'metadata.csv' 2>/dev/null | head -1)
DATASET_ROOT=$(dirname "$METADATA" 2>/dev/null)

miss=0
[ -n "$DIT" ] && [ -e "$DIT" ] || { echo "[ERROR] Fun-5B-Control DiT not found in $MODELS"; miss=1; }
[ -n "$T5" ]  && [ -e "$T5" ]  || { echo "[ERROR] umt5 fp8 text encoder not found in $MODELS"; miss=1; }
[ -n "$VAE" ] && [ -e "$VAE" ] || { echo "[ERROR] Wan2.2 VAE not found in $MODELS"; miss=1; }
[ -n "$METADATA" ] && [ -e "$METADATA" ] || { echo "[ERROR] metadata.csv not found under /workspace/data"; miss=1; }
[ "$miss" = "1" ] && exit 1

echo "DiT      : $DIT"
echo "T5 (fp8) : $T5"
echo "VAE      : $VAE"
echo "dataset  : $DATASET_ROOT  (metadata: $METADATA)"
echo "res      : ${WIDTH}x${HEIGHT} x ${NUM_FRAMES}f | FULL DiT | lr $LR"
echo "schedule : repeat=$DATASET_REPEAT epochs=$NUM_EPOCHS | save once/epoch | sigma [$MINB,$MAXB]"

# ---- preflight: metadata must have control_video column ----
python - "$METADATA" <<'PY'
import csv, sys
r = next(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
need = {"video", "control_video", "prompt"}; have = set(r.keys())
missing = need - have
print("[metadata] columns:", sorted(have))
if missing:
    print("[metadata] MISSING", sorted(missing), "- regenerate with create_metadata_csv.py option 4")
    sys.exit(1)
PY

mkdir -p "$OUTPUT"
MODEL_PATHS="[\"$DIT\", \"$T5\", \"$VAE\"]"

# ---- optional VRAM fallbacks ----
EXTRA_ARGS=""
[ "$GC_OFFLOAD" = "1" ] && EXTRA_ARGS="$EXTRA_ARGS --use_gradient_checkpointing_offload"
[ "$ADAM8BIT" = "1" ]  && EXTRA_ARGS="$EXTRA_ARGS --customized_optimizer bitsandbytes.optim.Adam8bit"

accelerate launch examples/wanvideo/model_training/train.py \
  --task sft \
  --dataset_base_path "$DATASET_ROOT" \
  --dataset_metadata_path "$METADATA" \
  --data_file_keys "video,control_video" \
  --extra_inputs "control_video" \
  --height "$HEIGHT" --width "$WIDTH" --num_frames "$NUM_FRAMES" \
  --dataset_repeat "$DATASET_REPEAT" \
  --model_paths "$MODEL_PATHS" \
  --fp8_models "$T5" \
  --learning_rate "$LR" \
  --num_epochs "$NUM_EPOCHS" \
  --max_timestep_boundary "$MAXB" \
  --min_timestep_boundary "$MINB" \
  --trainable_models "dit" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT" \
  --use_gradient_checkpointing \
  --enable_tensorboard_log \
  $EXTRA_ARGS

# OOM order (edit the flags at the top of this file):
#   1) GC_OFFLOAD=1
#   2) ADAM8BIT=1        (biggest optimizer-VRAM win for full DiT)
#   3) NUM_FRAMES=25     (keep (n-1)%4==0)
