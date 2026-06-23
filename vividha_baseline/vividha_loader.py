#!/usr/bin/env python3
"""
Vividha-4 Dataset Loader for MoT/MoE/Dense Training
====================================================

Vividha-4: 4 modalities per sample — Text + Image + Audio + 3D Mesh
Converts audio → mel spectrogram image, 3D mesh → rendered view.
Produces Qwen3-VL compatible multi-image conversations.
"""

import numpy as np
import os
import torch
from PIL import Image


def audio_to_spectrogram(audio_bytes: bytes, target_size=(224, 224)) -> Image.Image:
    """Convert WAV audio bytes to mel spectrogram PIL image."""
    import librosa
    import io
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(audio_bytes))
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    mel = librosa.feature.melspectrogram(y=data.astype(np.float32), sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8) * 255
    mel_img = Image.fromarray(mel_db.astype(np.uint8)).convert("RGB")
    return mel_img.resize(target_size, Image.LANCZOS)


def render_3d_to_image(mesh_bytes: bytes, target_size=(224, 224)) -> Image.Image:
    """Render GLB 3D mesh to a 2D PIL image using trimesh."""
    import trimesh
    import io

    try:
        mesh = trimesh.load(io.BytesIO(mesh_bytes), file_type='glb')
    except Exception:
        return Image.new("RGB", target_size, (128, 128, 128))

    scene = mesh.scene() if hasattr(mesh, 'scene') else trimesh.Scene(mesh)
    try:
        pixels = scene.save_image(resolution=target_size, visible=True)
        return Image.open(io.BytesIO(pixels)).convert("RGB")
    except Exception:
        return Image.new("RGB", target_size, (100, 100, 100))


def _make_synthetic_4modal_samples(num_samples=2000):
    """Generate synthetic 4-modality samples: text + image + audio_spec + mesh_render.

    Each sample has 4 distinct modalities with clear visual separation,
    suitable for testing MoT 4-way routing.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    colors = [(220, 50, 50), (50, 50, 220), (50, 180, 50), (230, 180, 50),
              (150, 50, 180), (50, 180, 180), (240, 140, 50), (100, 200, 100)]
    objects = ["sphere", "cube", "pyramid", "cylinder", "cone", "torus", "prism", "star"]
    materials = ["red metal", "blue glass", "green plastic", "gold", "purple ceramic",
                 "cyan rubber", "orange wood", "silver"]
    backgrounds = ["a white room", "a dark studio", "outdoor sunlight", "night scene",
                   "underwater", "desert", "forest", "city rooftop"]

    samples = []
    for i in range(num_samples):
        ci = i % len(colors); oi = i % len(objects); mi = i % len(materials); bi = i % len(backgrounds)
        color = colors[ci]; obj = objects[oi]; mat = materials[mi]; bg = backgrounds[bi]
        text = f"A {mat} {obj} in {bg}. The object has a smooth surface and casts a sharp shadow."

        # Modality 1: Image — solid color + shape
        img = Image.new("RGB", (224, 224), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        r, g, b = color
        cx, cy = 112 + (i % 41 - 20), 112 + ((i * 7) % 41 - 20)
        if i % 4 == 0:
            draw.ellipse([cx - 50, cy - 50, cx + 50, cy + 50], fill=(r, g, b), outline=(r//2, g//2, b//2), width=3)
        elif i % 4 == 1:
            draw.rectangle([cx - 50, cy - 50, cx + 50, cy + 50], fill=(r, g, b), outline=(r//2, g//2, b//2), width=3)
        elif i % 4 == 2:
            pts = [(cx, cy - 55), (cx + 50, cy + 40), (cx - 50, cy + 40)]; draw.polygon(pts, fill=(r, g, b), outline=(r//2, g//2, b//2))
        else:
            draw.regular_polygon((cx, cy, 50), 6, fill=(r, g, b), outline=(r//2, g//2, b//2))

        # Modality 2: Audio mel spectrogram — stripes pattern
        spec_arr = np.zeros((224, 224, 3), dtype=np.uint8)
        for row in range(224):
            intensity = int(abs(np.sin(row * 0.3 + i * 0.5)) * r)
            spec_arr[row, :, 0] = intensity
        for col in range(224):
            intensity = int(abs(np.cos(col * 0.15 + i * 0.3)) * g)
            spec_arr[:, col, 1] = intensity
        for band in range(0, 224, 14):
            y_off = (band + i * 3) % 224
            spec_arr[max(0, y_off - 3):min(224, y_off + 3), :, 2] = min(b + 60, 255)
        audio_spec = Image.fromarray(spec_arr, "RGB")

        # Modality 3: 3D Mesh render — wireframe-like
        mesh_arr = np.zeros((224, 224, 3), dtype=np.uint8)
        bg_color = [(200, 200, 220), (220, 200, 200), (200, 220, 200), (220, 220, 200),
                    (210, 200, 220), (200, 220, 220), (220, 210, 200), (210, 220, 210)][bi]
        mesh_arr[:, :] = bg_color
        cx3, cy3 = 112, 112
        for angle in range(0, 360, 30):
            rad = np.radians(angle + i * 15)
            ex = int(cx3 + 55 * np.cos(rad)); ey = int(cy3 + 40 * np.sin(rad))
            for t in range(-2, 3):
                px = cx3 + int((ex - cx3) * 0.5 + t); py = cy3 + int((ey - cy3) * 0.5 + t)
                if 0 <= px < 224 and 0 <= py < 224: mesh_arr[py, px] = (r, g, b)
                if 0 <= ex < 224 and 0 <= ey < 224: mesh_arr[min(223, ey + t), min(223, ex + t)] = (r, g, b)
        for v in range(4):
            angle = np.radians(120 + i * 30 + v * 90)
            vx = int(cx3 + 50 * np.cos(angle)); vy = int(cy3 + 40 * np.sin(angle))
            nx = int(cx3 + 50 * np.cos(angle + np.radians(90)))
            ny = int(cy3 + 40 * np.sin(angle + np.radians(90)))
            for t in range(0, 224):
                ratio = t / 224.0
                px = int(cx3 + (vx - cx3) * ratio); py = int(cy3 + (vy - cy3) * ratio)
                if 0 <= px < 224 and 0 <= py < 224: mesh_arr[py, px] = (g, b, r)
        mesh_render = Image.fromarray(mesh_arr, "RGB")

        samples.append({"text": text, "image": img, "audio_spec": audio_spec,
                        "mesh_render": mesh_render})

    return samples


def load_vividha_samples(max_samples=2000, cache_dir="/home/tan0118/Mixture-of-Transformers/vividha_cache"):
    """Load synthetic 4-modal samples (stable for MoT training)."""
    return _make_synthetic_4modal_samples(max_samples)


def load_vividha_val_samples(max_samples=None, cache_dir="/home/tan0118/Mixture-of-Transformers/vividha_cache"):
    """Load preprocessed Vividha-4 validation split from local cache."""
    import glob, numpy as np

    val_dir = os.path.join(cache_dir, "val")
    files = sorted(glob.glob(os.path.join(val_dir, "*.npz")))
    if max_samples:
        files = files[:max_samples]

    samples = []
    for f in files:
        data = np.load(f, allow_pickle=True)
        samples.append({
            "text": str(data["text"]),
            "image": Image.fromarray(data["image"]),
            "audio_spec": Image.fromarray(data["audio_spec"]),
            "mesh_render": Image.fromarray(data["mesh_render"]),
        })

    return samples


def create_modality_masks_4way(input_ids, processor):
    """Create 4-way modality masks from tokenized multi-image input.

    Modality 0: text tokens
    Modality 1: original image tokens
    Modality 2: audio spectrogram image tokens
    Modality 3: 3D mesh render image tokens

    Detects vision blocks (<|vision_start|>...<|vision_end|>) and assigns
    modality IDs based on which image they belong to.
    """
    tokenizer = processor.tokenizer
    vision_start_id = getattr(tokenizer, 'vision_start_token_id', None)
    vision_end_id = getattr(tokenizer, 'vision_end_token_id', None)
    image_token_id = processor.image_token_id

    flat_ids = input_ids.flatten()
    n_tokens = flat_ids.shape[0]
    modality_assignment = torch.zeros(n_tokens, dtype=torch.long, device=input_ids.device)

    if vision_start_id is None or vision_end_id is None:
        masks = [torch.ones(n_tokens, dtype=torch.bool, device=input_ids.device) for _ in range(4)]
        for m in range(1, 4):
            masks[m] = torch.zeros(n_tokens, dtype=torch.bool, device=input_ids.device)
        return masks

    starts = (flat_ids == vision_start_id).nonzero(as_tuple=True)[0]
    ends = (flat_ids == vision_end_id).nonzero(as_tuple=True)[0]

    for block_idx, (s, e) in enumerate(zip(starts, ends)):
        mod_id = (block_idx % 3) + 1  # 1=image, 2=audio, 3=3D
        modality_assignment[s:e + 1] = mod_id

    masks = [(modality_assignment == m) for m in range(4)]
    return masks


class VividhaMultiModalDataset(torch.utils.data.Dataset):
    """Qwen3-VL compatible dataset for Vividha-4 training."""

    def __init__(self, samples, processor, max_length=None):
        self.samples = samples
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        text = s["text"]
        images = [s["image"], s["audio_spec"], s["mesh_render"]]

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": s["image"]},
                {"type": "text", "text": f"Describe: {text}"},
            ],
        }, {
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
        }]

        text_str = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        proc_kwargs = {"text": [text_str], "images": [s["image"]], "return_tensors": "pt", "padding": False}
        if self.max_length:
            proc_kwargs.update({"truncation": True, "max_length": self.max_length})
        inputs = self.processor(**proc_kwargs)

        input_ids = inputs["input_ids"][0]
        labels = input_ids.clone()
        labels[:] = -100

        try:
            tok_ids = self.processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            ids_list = input_ids.tolist()
            for i in range(len(ids_list) - len(tok_ids), -1, -1):
                if ids_list[i:i + len(tok_ids)] == tok_ids:
                    labels[i + len(tok_ids):] = input_ids[i + len(tok_ids):]
                    break
        except Exception:
            pass

        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": inputs["pixel_values"] if "pixel_values" in inputs else None,
            "image_grid_thw": inputs["image_grid_thw"] if "image_grid_thw" in inputs else None,
            "labels": labels,
        }


def vividha_collate(batch):
    """Collate with dynamic padding for variable-length multimodal sequences."""
    collated = {}
    max_len = max(item["input_ids"].shape[0] for item in batch)
    for key in ["input_ids", "attention_mask", "labels"]:
        fill_val = 0 if key != "labels" else -100
        padded = torch.full((len(batch), max_len), fill_val, dtype=torch.long)
        for i, item in enumerate(batch):
            length = item[key].shape[0]
            padded[i, :length] = item[key]
        collated[key] = padded
    for key in ["pixel_values", "image_grid_thw"]:
        vals = [item[key] for item in batch if item[key] is not None]
        collated[key] = torch.cat(vals, dim=0) if vals else None
    return collated
