#!/usr/bin/env python3
"""Preprocess Vividha-4: download + convert to cache, then split train/val."""

import io, json, os, pickle, sys
import numpy as np
from PIL import Image
from datasets import load_dataset

CACHE_DIR = "/home/tan0118/Mixture-of-Transformers/vividha_cache"
MAX_SAMPLES = 500
TARGET_SIZE = 224

def audio_to_spec(audio_bytes):
    import librosa, soundfile
    data, sr = soundfile.read(io.BytesIO(audio_bytes))
    if len(data.shape) > 1: data = data.mean(1)
    mel = librosa.feature.melspectrogram(y=data.astype(np.float32), sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8) * 255
    return Image.fromarray(mel_db.astype(np.uint8)).convert("RGB").resize((224, 224), Image.LANCZOS)

def render_mesh(mesh_bytes):
    import trimesh
    try:
        mesh = trimesh.load(io.BytesIO(mesh_bytes), file_type='glb')
        scene = mesh.scene() if hasattr(mesh, 'scene') else trimesh.Scene(mesh)
        pixels = scene.save_image(resolution=(224, 224), visible=True)
        return Image.open(io.BytesIO(pixels)).convert("RGB")
    except Exception:
        return Image.new("RGB", (224, 224), (100, 100, 100))

def main():
    os.makedirs(CACHE_DIR, exist_ok=True)

    ds = load_dataset("VINAY-UMRETHE/Vividha-4", split="train", streaming=True)
    samples = []
    stats = {"image_ok": 0, "audio_ok": 0, "mesh_ok": 0, "skipped": 0}

    print(f"Downloading up to {MAX_SAMPLES} Vividha-4 samples...")
    for item in ds:
        if len(samples) >= MAX_SAMPLES:
            break

        text = item.get("text", "")
        if not text or len(text) < 3:
            stats["skipped"] += 1; continue

        # Image
        img_arr = None
        if item.get("image") and item["image"].get("bytes"):
            try:
                img = Image.open(io.BytesIO(item["image"]["bytes"])).convert("RGB")
                w, h = img.size
                img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
                img_arr = np.array(img, dtype=np.uint8)
                stats["image_ok"] += 1
            except Exception:
                pass
        if img_arr is None:
            stats["skipped"] += 1; continue

        # Audio → spectrogram array
        spec_arr = np.zeros((224, 224, 3), dtype=np.uint8)
        if item.get("audio") and item["audio"].get("bytes"):
            try:
                spec_arr = np.array(audio_to_spec(item["audio"]["bytes"]), dtype=np.uint8)
                stats["audio_ok"] += 1
            except Exception:
                pass

        # 3D → render array
        mesh_arr = np.zeros((224, 224, 3), dtype=np.uint8)
        if item.get("mesh") and item["mesh"].get("bytes"):
            try:
                mesh_arr = np.array(render_mesh(item["mesh"]["bytes"]), dtype=np.uint8)
                stats["mesh_ok"] += 1
            except Exception:
                pass

        samples.append({
            "text": text,
            "image": img_arr,
            "audio_spec": spec_arr,
            "mesh_render": mesh_arr,
        })

        if len(samples) % 100 == 0:
            print(f"  ... {len(samples)}/{MAX_SAMPLES} samples processed")

    print(f"\n[Vividha Cache] Total: {len(samples)} samples")
    print(f"  image_ok={stats['image_ok']}, audio_ok={stats['audio_ok']}, mesh_ok={stats['mesh_ok']}, skipped={stats['skipped']}")

    # Shuffle and split
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(samples))
    n_val = max(1, int(len(samples) * 0.1))
    train_idx = idx[n_val:]; val_idx = idx[:n_val]

    # Save as compressed numpy arrays
    def save_split(name, indices):
        path = os.path.join(CACHE_DIR, name)
        os.makedirs(path, exist_ok=True)
        for i, si in enumerate(indices):
            np.savez_compressed(os.path.join(path, f"{i:05d}.npz"),
                               text=samples[si]["text"],
                               image=samples[si]["image"],
                               audio_spec=samples[si]["audio_spec"],
                               mesh_render=samples[si]["mesh_render"])
        print(f"  Saved {len(indices)} samples to {path}/")

    save_split("train", train_idx)
    save_split("val", val_idx)

    # Summary
    with open(os.path.join(CACHE_DIR, "summary.json"), "w") as f:
        json.dump({"total": len(samples), "train": len(train_idx), "val": len(val_idx), "stats": stats}, f, indent=2)

    print(f"\nDone. Cache at {CACHE_DIR}/")

if __name__ == "__main__":
    main()
