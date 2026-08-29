#!/usr/bin/env bash
# =============================================================================
#  Wan2.2-Fun-5B-Control -> VIDEO REFINER (degraded -> clean, paired)  [vast.ai]
#  LoRA fine-tune on the PRETRAINED Fun-Control tract (dit.in_dim=148).
#  The degraded clip (control_video/) is VAE-encoded and concatenated to the
#  noisy latent; the model learns to reconstruct the clean clip (video/).
#
#  Run inside tmux:   tmux new -s t 'bash /workspace/DiffSynth-Studio/train_funcontrol_lora_vast.sh'
#
#  Dataset layout under /workspace/data (upload it yourself):
#     <root>/video/xxx.mp4          clean target
#     <root>/control_video/xxx.mp4  degraded (same filename)
#     <root>/metadata.csv           columns: video,control_video,prompt
# =============================================================================
set -e

REPO="/workspace/DiffSynth-Studio"
MODELS="/workspace/models"
OUTPUT="/workspace/output/Wan2.2-Fun-5B-Control_Refiner_LoRA"

# ---- resolution / clip length (720p native; 704 & 1280 divisible by 32) ----
HEIGHT=704
WIDTH=1280
NUM_FRAMES=41

# ---- training settings (LoRA) ----
LR=1e-4
LORA_RANK=128
DATASET_REPEAT=2
NUM_EPOCHS=5
# NOTE: no --save_steps -> DiffSynth saves exactly ONCE PER EPOCH (runner.py).

# ---- noise range: Fun-Control trains the FULL range (control at every step) ----
MINB=0.0
MAXB=1.0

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
echo "res      : ${WIDTH}x${HEIGHT} x ${NUM_FRAMES}f | LoRA rank $LORA_RANK | lr $LR"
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
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank "$LORA_RANK" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT" \
  --use_gradient_checkpointing \
  --enable_tensorboard_log

# OOM fallbacks (add above, in order):
#   --use_gradient_checkpointing_offload
#   set NUM_FRAMES=25   (keep (n-1)%4==0)
