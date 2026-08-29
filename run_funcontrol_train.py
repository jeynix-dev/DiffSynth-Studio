"""
Robust launcher for Wan2.2-Fun-5B-Control refiner training.

Why this exists: Windows `cmd` mangles quotes/JSON and its `if (...)` blocks break
on parentheses inside echo text. Doing preflight + launch in Python removes ALL of
that: paths are validated here, model_paths.json is written here, and `accelerate`
is invoked with an argv list (shell=False) so there is zero quoting ambiguity.

Usage (from the activated deef2 env):
    python run_funcontrol_train.py --mode lora
    python run_funcontrol_train.py --mode full --num_frames 81
    python run_funcontrol_train.py --mode lora --smoke      # 1 pair, 17 frames, 1 step
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent


def die(msg: str):
    print(f"\n[launcher][ERROR] {msg}\n")
    sys.exit(1)


def check_file(label: str, p: str):
    if not Path(p).exists():
        die(f"{label} not found: {p}")
    print(f"[launcher] {label}: {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--dit", default="F:/Temp/Wan2.2-Fun-5B-Control/diffusion_pytorch_model.safetensors")
    ap.add_argument("--te", default="G:/ComfyUI_windows_portable/ComfyUI/models/text_encoders/umt5-xxl-enc-fp8_e4m3fn.safetensors")
    ap.add_argument("--vae", default="G:/ComfyUI_windows_portable/ComfyUI/models/vae/Wan2.2_VAE_5b.pth")
    ap.add_argument("--tokenizer", default="G:/Lora/DiffSynth-Studio/0000/DiffSynth-Studio/models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl")
    ap.add_argument("--dataset", default="data/refiner_control")
    ap.add_argument("--metadata", default=None, help="default: <dataset>/metadata.csv")
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--num_frames", type=int, default=81)
    ap.add_argument("--dataset_repeat", type=int, default=1)
    ap.add_argument("--num_epochs", type=int, default=5)
    ap.add_argument("--save_steps", type=int, default=1000)
    ap.add_argument("--minb", type=float, default=0.0)
    ap.add_argument("--maxb", type=float, default=1.0)
    ap.add_argument("--lr", default=None, help="default: 1e-4 (lora) / 1e-5 (full)")
    ap.add_argument("--lora_rank", type=int, default=128)
    ap.add_argument("--gc_offload", action="store_true", help="OOM fallback: offload GC activations to CPU")
    ap.add_argument("--adam8bit", action="store_true", help="OOM fallback: bitsandbytes 8-bit Adam (full mode)")
    ap.add_argument("--smoke", action="store_true", help="1 pair / 17 frames / 1 step sanity run")
    args = ap.parse_args()

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")

    dataset_base = args.dataset
    metadata = args.metadata or f"{dataset_base}/metadata.csv"

    # ---- attention backend (informational) ----------------------------------
    try:
        from diffsynth.models.wan_video_dit import (
            FLASH_ATTN_3_AVAILABLE as a, FLASH_ATTN_2_AVAILABLE as b, SAGE_ATTN_AVAILABLE as c,
        )
        active = ("FlashAttention3 (exact)" if a else "FlashAttention2 (exact)" if b
                  else "SageAttention (QUANTIZED - quality risk!)" if c else "SDPA (exact)")
        print(f"[launcher][attention] FA3={a} FA2={b} Sage={c} -> ACTIVE: {active}")
    except Exception as e:
        print(f"[launcher][attention] check skipped: {e}")

    # ---- validate inputs -----------------------------------------------------
    check_file("DiT", args.dit)
    check_file("TextEncoder(fp8)", args.te)
    check_file("VAE", args.vae)
    if not Path(args.tokenizer).is_dir():
        die(f"tokenizer dir not found: {args.tokenizer}")
    print(f"[launcher] tokenizer: {args.tokenizer}")
    check_file("metadata", metadata)

    # ---- metadata columns + pair existence ----------------------------------
    with open(metadata, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        first = next(reader, None)
    need = {"video", "control_video", "prompt"}
    missing = need - cols
    if missing:
        die(f"metadata.csv missing columns {sorted(missing)} (have {sorted(cols)}). "
            f"Regenerate with create_dataset/create_metadata_csv.py option 4.")
    print(f"[launcher] metadata columns OK: {sorted(cols)}")
    if first is not None:
        for k in ("video", "control_video"):
            fp = Path(dataset_base) / first[k]
            if not fp.exists():
                die(f"first row {k} file missing on disk: {fp}")
        print(f"[launcher] first pair OK: {first['video']}  <-  {first['control_video']}")

    # ---- resolve mode --------------------------------------------------------
    if args.smoke:
        num_frames, num_epochs, save_steps = 17, 1, 1
        metadata_smoke = Path(dataset_base) / "metadata_smoke.csv"
        with open(metadata, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(metadata_smoke, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["video", "control_video", "prompt"])
            w.writeheader(); w.writerow(rows[0])
        metadata = str(metadata_smoke)
        out_tag = "_smoke_Fun5B_Control"
        print(f"[launcher] SMOKE: 1 pair / 17 frames / 1 step -> {metadata}")
    else:
        num_frames, num_epochs, save_steps = args.num_frames, args.num_epochs, args.save_steps
        out_tag = f"Wan2.2-Fun-5B-Control_Refiner_{'LoRA' if args.mode == 'lora' else 'FULL'}"

    lr = args.lr or ("1e-4" if args.mode == "lora" else "1e-5")
    output_path = f"./models/train/{out_tag}"
    Path(output_path).mkdir(parents=True, exist_ok=True)

    model_paths_file = str(Path(output_path) / "model_paths.json")
    with open(model_paths_file, "w", encoding="utf-8") as f:
        json.dump([args.dit, args.te, args.vae], f)

    # ---- build accelerate command (argv list; no shell quoting) --------------
    cmd = [
        "accelerate", "launch",
        "--num_processes", "1", "--num_machines", "1",
        "--mixed_precision", "no", "--dynamo_backend", "no",
        "examples/wanvideo/model_training/train.py",
        "--task", "sft",
        "--dataset_base_path", dataset_base,
        "--dataset_metadata_path", metadata,
        "--data_file_keys", "video,control_video",
        "--extra_inputs", "control_video",
        "--height", str(args.height),
        "--width", str(args.width),
        "--num_frames", str(num_frames),
        "--dataset_repeat", str(args.dataset_repeat),
        "--model_paths", model_paths_file,
        "--tokenizer_path", args.tokenizer,
        "--fp8_models", args.te,
        "--learning_rate", str(lr),
        "--num_epochs", str(num_epochs),
        "--save_steps", str(save_steps),
        "--max_timestep_boundary", str(args.maxb),
        "--min_timestep_boundary", str(args.minb),
    ]
    if args.mode == "lora":
        cmd += ["--lora_base_model", "dit",
                "--lora_target_modules", "q,k,v,o,ffn.0,ffn.2",
                "--lora_rank", str(args.lora_rank)]
    else:
        cmd += ["--trainable_models", "dit"]
    cmd += ["--remove_prefix_in_ckpt", "pipe.dit.",
            "--output_path", output_path,
            "--use_gradient_checkpointing"]
    if args.gc_offload:
        cmd += ["--use_gradient_checkpointing_offload"]
    if args.adam8bit:
        cmd += ["--customized_optimizer", "bitsandbytes.optim.Adam8bit"]
    if not args.smoke:
        cmd += ["--enable_tensorboard_log"]

    print("\n" + "=" * 70)
    print(f" Wan2.2-Fun-5B-Control REFINER  mode={args.mode}"
          f"{'  [SMOKE]' if args.smoke else ''}")
    print(f" res={args.width}x{args.height} x {num_frames}f   lr={lr}"
          f"   epochs={num_epochs} repeat={args.dataset_repeat} save={save_steps}")
    print(f" sigma range [{args.minb}, {args.maxb}]   out={output_path}")
    print("=" * 70 + "\n", flush=True)

    proc = subprocess.run(cmd, cwd=str(REPO))
    print(f"\n[launcher] accelerate exit code: {proc.returncode}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
