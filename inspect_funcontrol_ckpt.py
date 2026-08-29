"""
Inspect a Wan2.2-Fun-5B-Control DiT checkpoint so we can finalize its entry in
diffsynth/configs/model_configs.py.

DiffSynth matches a model file to a config BY FILE HASH (see
diffsynth/models/model_loader.py -> auto_load_model -> hash_model_file). So to
make DiffSynth load Wan2.2-Fun-5B-Control we need, from the ACTUAL file:
    * model_hash  (hash_model_file of this exact .safetensors)
    * in_dim      (patch_embedding in-channels -> 48 latent + control channels)

Usage:
    python inspect_funcontrol_ckpt.py <path-to-Fun-5B-Control-DiT.safetensors>
"""
import sys
from pathlib import Path


def find_key(names, suffix):
    for n in names:
        if n.endswith(suffix):
            return n
    return None


def main():
    if len(sys.argv) < 2:
        print("usage: python inspect_funcontrol_ckpt.py <path-to-DiT.safetensors>")
        sys.exit(1)
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"ERROR: file not found: {path}")
        sys.exit(1)

    # 1) DiffSynth file hash (this is what MODEL_CONFIGS is matched against)
    try:
        from diffsynth.core.loader import hash_model_file
        model_hash = hash_model_file(str(path))
    except Exception as e:  # pragma: no cover
        model_hash = f"<could not compute: {e}>"

    # 2) Read key shapes without loading full tensors
    from safetensors import safe_open
    in_dim = out_dim = dim = None
    n_layers = 0
    has_img_emb = has_control_adapter = False
    with safe_open(str(path), framework="pt") as f:
        names = list(f.keys())
        pe = find_key(names, "patch_embedding.weight")
        if pe is not None:
            shp = f.get_slice(pe).get_shape()  # [dim, in_dim, kt, kh, kw]
            dim, in_dim = int(shp[0]), int(shp[1])
        head = find_key(names, "head.head.weight")
        if head is not None:
            out_dim = int(f.get_slice(head).get_shape()[0])
        # count transformer blocks
        idxs = set()
        for n in names:
            if n.startswith("blocks.") or ".blocks." in n:
                part = n.split("blocks.", 1)[1]
                num = part.split(".", 1)[0]
                if num.isdigit():
                    idxs.add(int(num))
        n_layers = (max(idxs) + 1) if idxs else 0
        has_img_emb = any("img_emb" in n for n in names)
        has_control_adapter = any("control_adapter" in n for n in names)
        rc = find_key(names, "ref_conv.weight")
        has_ref_conv = rc is not None
        in_dim_ref_conv = int(f.get_slice(rc).get_shape()[1]) if rc is not None else None

    latent_ch = 48  # Wan2.2 VAE
    control_ch = (in_dim - latent_ch) if in_dim else None

    print("=" * 70)
    print(f"file           : {path}")
    print(f"model_hash     : {model_hash}")
    print("-" * 70)
    print(f"patch_embedding: dim={dim}  in_dim={in_dim}  (out_dim={out_dim})")
    print(f"blocks         : {n_layers}")
    print(f"img_emb        : {has_img_emb}  (require_clip_embedding)")
    print(f"control_adapter: {has_control_adapter}  (camera control)")
    print(f"ref_conv       : {has_ref_conv}  (in_dim_ref_conv={in_dim_ref_conv})")
    if in_dim:
        # Fun-5B-Control (InP+Control): in_dim = noisy + control + masked_latent + mask
        expect = latent_ch + latent_ch + latent_ch + 4  # 48+48+48+4 = 148
        print(f"channels       : in_dim={in_dim}  (expected 148 = 48 noisy + 48 control + 48 masked + 4 mask)")
        if in_dim != expect:
            print(f"               -> NOTE: in_dim != {expect}; re-derive the y layout before training.")
    print("=" * 70)
    print("UNCOMMENT the Wan2.2-Fun-5B-Control block in")
    print("diffsynth/configs/model_configs.py and paste this model_hash:")
    print("-" * 70)
    print(f'    "model_hash": "{model_hash}",')
    print("-" * 70)
    print("Full entry (should already match the template in model_configs.py):")
    print(f'''    {{
        "model_hash": "{model_hash}",
        "model_name": "wan_video_dit",
        "model_class": "diffsynth.models.wan_video_dit.WanModel",
        "extra_kwargs": {{'has_image_input': False, 'patch_size': [1, 2, 2], 'in_dim': {in_dim}, 'dim': {dim}, 'ffn_dim': 14336, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': {out_dim}, 'num_heads': 24, 'num_layers': {n_layers}, 'eps': 1e-06, 'seperated_timestep': True, 'require_clip_embedding': {has_img_emb}, 'require_vae_embedding': True, 'fuse_vae_embedding_in_latents': False, 'has_ref_conv': {has_ref_conv}, 'in_dim_ref_conv': {in_dim_ref_conv}}},
    }},''')


if __name__ == "__main__":
    main()
