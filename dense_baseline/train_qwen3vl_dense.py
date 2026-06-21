#!/usr/bin/env python3
"""
Qwen3-VL-2B Dense Transformer Fine-Tuning Baseline
====================================================

Standard dense transformer: no MoT, no MoE. Just LoRA fine-tuning
on the base Qwen3-VL model. Serves as the control baseline.
"""

import argparse
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Dataset (same synthetic multimodal dataset)
# ---------------------------------------------------------------------------

def _make_synthetic_multimodal_dataset(num_samples=50):
    from PIL import Image
    import numpy as np
    colors = {"red": (220, 50, 50), "blue": (50, 50, 220), "green": (50, 180, 50),
              "yellow": (230, 230, 50), "purple": (150, 50, 180), "orange": (240, 140, 50),
              "pink": (240, 150, 180), "cyan": (50, 200, 200), "brown": (150, 100, 70), "gray": (140, 140, 140)}
    objects = ["a solid {color} square", "a {color} rectangle with text", "a {color} background with a white circle",
               "a gradient from {color} to white", "a {color} image with diagonal stripes"]
    descriptions = ["This is {object}.", "The image shows {object}.", "A simple picture of {object}.",
                    "You are looking at {object}.", "An illustration: {object}."]
    samples = []
    for i in range(num_samples):
        color_name, color_rgb = list(colors.items())[i % len(colors)]
        obj_text = objects[i % len(objects)].format(color=color_name)
        caption = descriptions[i % len(descriptions)].format(object=obj_text)
        w, h = 224, 224
        img_array = np.zeros((h, w, 3), dtype=np.uint8)
        if i % 5 == 0: img_array[:, :] = color_rgb
        elif i % 5 == 1: img_array[:, :] = color_rgb; img_array[60:100, 40:184] = (255, 255, 255)
        elif i % 5 == 2: img_array[:, :] = color_rgb; yy, xx = np.ogrid[:h, :w]; mask = (xx - w//2)**2 + (yy - h//2)**2 < 60**2; img_array[mask] = (255, 255, 255)
        elif i % 5 == 3:
            for row in range(h): ratio = row / h; img_array[row, :] = tuple(int(c * (1 - ratio) + 255 * ratio) for c in color_rgb)
        else: img_array[:, :] = color_rgb; [img_array.__setitem__((slice(r, r+10), slice(None)), (255, 255, 255)) for r in range(0, h, 30)]
        samples.append({"image": Image.fromarray(img_array, "RGB"), "caption": caption})
    return samples


def load_dataset(processor, max_length=384, max_samples=50):
    samples = _make_synthetic_multimodal_dataset(max_samples)

    class MultiModalDataset(torch.utils.data.Dataset):
        def __init__(self, samples, processor, max_length):
            self.samples = samples; self.processor = processor; self.max_length = max_length
        def __len__(self): return len(self.samples)
        def __getitem__(self, idx):
            s = self.samples[idx]
            messages = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": "Describe this image in detail."}]},
                        {"role": "assistant", "content": [{"type": "text", "text": s["caption"]}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = self.processor(text=[text], images=[s["image"]], return_tensors="pt", padding="max_length", max_length=self.max_length, truncation=True)
            input_ids = inputs["input_ids"][0]
            labels = input_ids.clone(); labels[:] = -100
            try:
                tok_ids = self.processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
                ids_list = input_ids.tolist()
                for i in range(len(ids_list) - len(tok_ids), -1, -1):
                    if ids_list[i:i + len(tok_ids)] == tok_ids: labels[i + len(tok_ids):] = input_ids[i + len(tok_ids):]; break
            except Exception: pass
            labels[inputs["attention_mask"][0] == 0] = -100
            mm_ids = inputs.get("mm_token_type_ids", None)
            return {"input_ids": input_ids, "attention_mask": inputs["attention_mask"][0], "pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"], "labels": labels, "mm_token_type_ids": mm_ids[0] if mm_ids is not None else None}

    return MultiModalDataset(samples, processor, max_length)


def _multimodal_collate(batch):
    collated = {}
    for key in ["input_ids", "attention_mask", "mm_token_type_ids", "labels"]:
        if batch[0].get(key) is not None: collated[key] = torch.stack([item[key] for item in batch])
    for key in ["pixel_values", "image_grid_thw"]:
        collated[key] = torch.cat([item[key] for item in batch], dim=0) if batch[0].get(key) is not None else None
    return collated


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

def apply_lora(model, r=8, alpha=16, dropout=0.05):
    from peft import get_peft_model, LoraConfig, TaskType
    for param in model.parameters(): param.requires_grad = False
    lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha, lora_dropout=dropout,
                             target_modules=r".*\.(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj)", bias="none")
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[LoRA] Trainable: {trainable/1e6:.1f}M")
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, dataloader, args, device):
    model.eval(); total_loss = 0.0; num_batches = 0
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device); labels = batch["labels"].to(device)
        pixel_values = batch.get("pixel_values"); image_grid_thw = batch.get("image_grid_thw")
        if pixel_values is not None: pixel_values = pixel_values.to(device)
        if image_grid_thw is not None: image_grid_thw = image_grid_thw.to(device)
        kwargs = {"input_ids": input_ids, "labels": labels}
        if pixel_values is not None: kwargs["pixel_values"] = pixel_values; kwargs["image_grid_thw"] = image_grid_thw
        if batch.get("mm_token_type_ids") is not None: kwargs["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")):
            outputs = model(**kwargs)
            total_loss += outputs.loss.item(); num_batches += 1
    model.train()
    return total_loss / max(1, num_batches)


# ---------------------------------------------------------------------------
# Training Args
# ---------------------------------------------------------------------------

@dataclass
class TrainingArgs:
    model_name: str = "/home/tan0118/Qwen3-VL-2B-Instruct"
    precision: str = "fp16"; gradient_checkpointing: bool = True; use_lora: bool = True
    lora_r: int = 8; lora_alpha: int = 16; lora_dropout: float = 0.05
    output_dir: str = "./mot_qwen3vl_dense_output"
    num_epochs: int = 1; batch_size: int = 1; gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4; weight_decay: float = 0.01; warmup_ratio: float = 0.03
    max_length: int = 384; max_grad_norm: float = 1.0; log_interval: int = 3
    max_train_samples: int = 50; val_ratio: float = 0.2; seed: int = 42
    eval_interval: int = 0; save_steps: int = 500


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda": raise RuntimeError("CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0); vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {gpu_name}, {vram_gb:.1f} GB VRAM")
    print(f"[Config] Dense Transformer (standard LoRA fine-tuning)")

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)

    print(f"\n[Step 1/3] Loading model & processor...")
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=compute_dtype, trust_remote_code=True, device_map=None)
    if args.gradient_checkpointing: model.gradient_checkpointing_enable()

    if args.use_lora:
        print("\n[Step 2/3] Applying LoRA...")
        model = apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    else:
        for param in model.parameters(): param.requires_grad = True

    model = model.to(device); model.train()

    print("\n[Step 3/3] Loading dataset & training...")
    dataset = load_dataset(processor, args.max_length, args.max_train_samples)
    from torch.utils.data import random_split
    n_val = max(1, int(len(dataset) * args.val_ratio)); n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=_multimodal_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_multimodal_collate)
    print(f"  Dataset: {n_train} train + {n_val} val, {len(train_loader)} batches/epoch")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps: return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if args.precision == "fp16" else None
    os.makedirs(args.output_dir, exist_ok=True)

    val_loss_before = evaluate(model, val_loader, args, device)
    print(f"\n[Eval] Initial Val Loss: {val_loss_before:.4f}")

    print(f"\n[Training] {total_steps} steps..."); print("=" * 50)
    global_step = 0; total_loss = 0.0; start_time = time.time()

    for epoch in range(args.num_epochs):
        epoch_loss = 0.0; optimizer.zero_grad()
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device); labels = batch["labels"].to(device)
            pixel_values = batch.get("pixel_values"); image_grid_thw = batch.get("image_grid_thw")
            if pixel_values is not None: pixel_values = pixel_values.to(device)
            if image_grid_thw is not None: image_grid_thw = image_grid_thw.to(device)
            kwargs = {"input_ids": input_ids, "labels": labels}
            if pixel_values is not None: kwargs["pixel_values"] = pixel_values; kwargs["image_grid_thw"] = image_grid_thw
            if batch.get("mm_token_type_ids") is not None: kwargs["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)

            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")):
                outputs = model(**kwargs)
                loss = outputs.loss / args.gradient_accumulation_steps

            if scaler is not None: scaler.scale(loss).backward()
            else: loss.backward()
            epoch_loss += loss.item() * args.gradient_accumulation_steps

            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                if scaler is not None: scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm); scaler.step(optimizer); scaler.update()
                else: torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm); optimizer.step()
                scheduler.step(); optimizer.zero_grad(); global_step += 1; total_loss += epoch_loss

                if global_step % args.log_interval == 0:
                    elapsed = time.time() - start_time; avg_loss = total_loss / global_step if global_step > 0 else 0.0
                    lr_now = scheduler.get_last_lr()[0]; mem_used = torch.cuda.memory_allocated(0) / 1e9
                    print(f"  Step {global_step:4d}/{total_steps} | Loss: {avg_loss:.4f} | LR: {lr_now:.2e} | VRAM: {mem_used:.1f}GB | Elapsed: {elapsed/60:.1f}m")
                epoch_loss = 0.0

    final_dir = os.path.join(args.output_dir, "final"); os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir); tokenizer.save_pretrained(final_dir)
    print(f"\n+ Training complete. Saved to {final_dir}")

    val_loss_after = evaluate(model, val_loader, args, device)
    print(f"\n[Eval] Final Val Loss: {val_loss_after:.4f}")
    delta = val_loss_before - val_loss_after
    print(f"[Eval] Val Loss improvement: {delta:+.4f} ({100*delta/val_loss_before:+.1f}%)")
    elapsed_min = (time.time() - start_time) / 60
    print(f"  Total time: {elapsed_min:.1f} min")


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL Dense Transformer Baseline")
    parser.add_argument("--precision", type=str, default="fp16"); parser.add_argument("--no_grad_ckpt", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--no_lora", action="store_false", dest="use_lora"); parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=1); parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4); parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=384); parser.add_argument("--max_train_samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--output_dir", type=str, default="./mot_qwen3vl_dense_output")
    raw_args = parser.parse_args()
    return TrainingArgs(**{k: v for k, v in vars(raw_args).items() if hasattr(TrainingArgs, k)})


if __name__ == "__main__":
    main(parse_args())
