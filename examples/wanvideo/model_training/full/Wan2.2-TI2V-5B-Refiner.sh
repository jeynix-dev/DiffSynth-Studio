#!/usr/bin/env bash
# =============================================================================
# Wan2.2-TI2V-5B  ->  Video-to-Video Refiner  (Family 1: concat conditioning)
# -----------------------------------------------------------------------------
# Idea: full fine-tune of the 5B DiT on DEGRADED -> CLEAN video pairs.
#   * data["video"]         = clean / hi-res target      (denoising target)
#   * data["control_video"] = degraded / artifacted clip (concat conditioning)
# The DiT patch_embedding is widened by 48 channels (--refiner_concat_cond 48),
# the extra channels are zero-initialised so step-0 == base model, and the
# degraded latent is concatenated to the noisy latent every step. Text-free:
# leave the "prompt" column empty; CFG is 1 during training.
#
# metadata.csv columns required:
#   video,control_video,prompt
#   clip_0001_clean.mp4,clip_0001_degraded.mp4,
#   ...
# (clean and degraded MUST be the same resolution / frame count / fps)
#
# Run from the DiffSynth-Studio repo root.
# =============================================================================

# --- edit these ---
DATASET_ROOT="data/refiner_pairs"                 # folder that holds the videos
METADATA="data/refiner_pairs/metadata.csv"        # video,control_video,prompt
OUTPUT="./models/train/Wan2.2-5B_Refiner_full"
HEIGHT=720
WIDTH=1280
NUM_FRAMES=49                                      # must satisfy (n-1)%4==0
# ------------------

accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path "$DATASET_ROOT" \
  --dataset_metadata_path "$METADATA" \
  --data_file_keys "video,control_video" \
  --height $HEIGHT \
  --width $WIDTH \
  --num_frames $NUM_FRAMES \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 5 \
  --save_steps 500 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT" \
  --trainable_models "dit" \
  --extra_inputs "control_video" \
  --refiner_concat_cond 48 \
  --use_gradient_checkpointing

# -----------------------------------------------------------------------------
# Notes
# -----------------------------------------------------------------------------
# * Full fine-tune of "dit" also trains the widened patch_embedding (the new
#   conditioning channels). If you prefer a lighter run, swap for LoRA:
#       --lora_base_model "dit" --lora_target_modules "q,k,v,o,ffn.0,ffn.2" --lora_rank 64
#   but ALSO keep patch_embedding trainable (LoRA alone will NOT learn the new
#   channels). Full fine-tune is the safe default on an H200-class GPU.
#
# * The saved checkpoint contains a 96-channel patch_embedding. For inference /
#   resume you MUST rebuild the same shape first (pass --refiner_concat_cond 48
#   again, or call dit.enable_refiner_concat_cond(48) before load_state_dict).
#
# * Light refiner (input is already a full clip, not pure noise): optionally
#   restrict training to the low-noise regime by adding
#       --max_timestep_boundary 0.5 --min_timestep_boundary 0
#   and use a matching low denoise strength at inference.
