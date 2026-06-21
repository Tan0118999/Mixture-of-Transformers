#!/usr/bin/env python3
"""
Qwen3-VL-2B Mixture-of-Experts (MoE) Fine-Tuning Baseline
===========================================================

Standard MoE: learnable router gates tokens to FFN experts.
Contrast with MoT: MoT uses modality-aware deterministic routing;
MoE uses learned top-k gating with load balancing.

Architecture:
  - Keep base attention (no MoT splitting)
  - Replace MLP with MoE FFN: router → top-1 gate → expert SwiGLU → merge
  - Load balancing auxiliary loss to prevent expert collapse
"""

import argparse
import copy
import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# MoE Utility: merge_modalities (same as MoT, reused here)
# ---------------------------------------------------------------------------

def merge_modalities(expert_outputs, modality_masks):
    if len(expert_outputs) == 1:
        return expert_outputs[0]
    total_tokens = modality_masks[0].shape[0]
    dim = expert_outputs[0].shape[-1]
    merged = torch.empty(total_tokens, dim, dtype=expert_outputs[0].dtype, device=expert_outputs[0].device)
    for i in range(len(expert_outputs)):
        merged[modality_masks[i]] = expert_outputs[i]
    return merged


# ---------------------------------------------------------------------------
# MoE FFN: router + experts
# ---------------------------------------------------------------------------

class MoEQwen3VLFFN(nn.Module):
    """MoE FFN with learnable router and n_experts SwiGLU MLPs."""

    def __init__(self, base_mlp: nn.Module, n_experts: int = 2, top_k: int = 1):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        hidden_size = base_mlp.hidden_size

        self.experts = nn.ModuleList([copy.deepcopy(base_mlp) for _ in range(n_experts)])
        self.router = nn.Linear(hidden_size, n_experts, bias=False)

        base_dtype = next(base_mlp.gate_proj.parameters()).dtype
        base_device = next(base_mlp.gate_proj.parameters()).device
        self.expert_norms = nn.ModuleList([
            nn.RMSNorm(hidden_size, eps=1e-6).to(dtype=base_dtype, device=base_device)
            for _ in range(n_experts)
        ])

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            output: [bsz * seq_len, D]
            load_balance_loss: scalar
        """
        n_tokens, dim = hidden_states.shape

        # Router logits and gates
        router_logits = self.router(hidden_states)  # [N, n_experts]

        # Top-k gating
        top_k_gates, top_k_indices = router_logits.topk(self.top_k, dim=-1)  # [N, top_k]

        # Softmax over selected experts
        router_probs = F.softmax(router_logits, dim=-1)  # [N, n_experts]
        top_k_probs = router_probs.gather(1, top_k_indices)  # [N, top_k]

        if self.top_k == 1:
            top_k_probs = top_k_probs.squeeze(-1)  # [N]
            top_k_indices = top_k_indices.squeeze(-1)  # [N]

        # Load balancing loss (Switch Transformer style)
        # f_i = fraction of tokens dispatched to expert i
        # P_i = average router probability for expert i
        n_tokens_f = n_tokens
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_indices.squeeze(-1) if self.top_k == 1 else top_k_indices[:, 0],
                                   num_classes=self.n_experts).float()  # [N, n_experts]
        fraction_per_expert = expert_mask.sum(dim=0) / n_tokens_f  # [n_experts]
        prob_per_expert = router_probs.mean(dim=0)  # [n_experts]
        load_balance_loss = (fraction_per_expert * prob_per_expert).sum() * self.n_experts

        # Dispatch tokens to experts
        expert_outputs = []
        expert_masks = []
        for i in range(self.n_experts):
            mask = (top_k_indices == i) if self.top_k == 1 else (top_k_indices[:, 0] == i)
            expert_masks.append(mask)
            if mask.sum() == 0:
                expert_outputs.append(torch.empty(0, dim, dtype=hidden_states.dtype, device=hidden_states.device))
                continue
            x_i = hidden_states[mask]
            x_i = x_i * top_k_probs[mask].unsqueeze(-1) if self.top_k == 1 else x_i
            x_i = self.experts[i](x_i)
            x_i = self.expert_norms[i](x_i)
            expert_outputs.append(x_i)

        merged = merge_modalities(expert_outputs, expert_masks)
        return merged, load_balance_loss


# ---------------------------------------------------------------------------
# MoE Decoder Layer: replaces MLP with MoE FFN
# ---------------------------------------------------------------------------

class MoEQwen3VLDecoderLayer(nn.Module):
    """Decoder layer with MoE FFN replacing the dense MLP."""

    def __init__(self, base_layer: nn.Module, layer_idx: int, n_experts: int = 2, top_k: int = 1):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = base_layer.input_layernorm
        self.post_attention_layernorm = base_layer.post_attention_layernorm
        self.self_attn = base_layer.self_attn
        self.mlp = MoEQwen3VLFFN(base_layer.mlp, n_experts=n_experts, top_k=top_k)

    def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, **kwargs,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        bsz, seq_len, dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(bsz * seq_len, dim)
        ffn_out, lb_loss = self.mlp(hidden_states_flat)
        hidden_states = residual + ffn_out.view(bsz, seq_len, dim)
        return hidden_states, lb_loss


# ---------------------------------------------------------------------------
# Model Conversion
# ---------------------------------------------------------------------------

def convert_qwen3vl_to_moe(model, n_experts=2, top_k=1, verbose=True):
    vl_model = model if hasattr(model, 'visual') else model
    if not hasattr(vl_model, 'visual'):
        vl_model = vl_model.model
    language_model = vl_model.language_model
    layers = language_model.layers
    num_layers = len(layers)

    if verbose:
        print(f"\n[MoE Conversion] n_experts={n_experts}, top_k={top_k}")
        print(f"[MoE Conversion] Converting {num_layers} decoder layers...")

    for idx, layer in enumerate(layers):
        layers[idx] = MoEQwen3VLDecoderLayer(layer, idx, n_experts=n_experts, top_k=top_k)
        if verbose and (idx == 0 or idx == num_layers - 1):
            print(f"  Layer {idx}: converted")

    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[MoE Conversion] Done. Total params: {total_params/1e9:.2f}B\n")
    return model


# ---------------------------------------------------------------------------
# Dataset (same as MoT — reuse synthetic multimodal)
# ---------------------------------------------------------------------------

def _make_synthetic_multimodal_dataset(num_samples=50):
    from PIL import Image
    import numpy as np
    colors = {"red": (220, 50, 50), "blue": (50, 50, 220), "green": (50, 180, 50),
              "yellow": (230, 230, 50), "purple": (150, 50, 180), "orange": (240, 140, 50),
              "pink": (240, 150, 180), "cyan": (50, 200, 200), "brown": (150, 100, 70), "gray": (140, 140, 140)}
    objects = ["a solid {color} square", "a {color} rectangle with text in the center",
               "a {color} background with a white circle", "a gradient from {color} to white",
               "a {color} image with diagonal stripes"]
    descriptions = ["This is {object}.", "The image shows {object}.",
                    "A simple picture of {object}. The main color is {color}.",
                    "You are looking at {object}. The dominant hue is {color}.",
                    "An illustration: {object}. The composition uses {color} as the primary color."]
    samples = []
    for i in range(num_samples):
        color_name, color_rgb = list(colors.items())[i % len(colors)]
        obj_text = objects[i % len(objects)].format(color=color_name)
        caption = descriptions[i % len(descriptions)].format(object=obj_text, color=color_name)
        w, h = 224, 224
        img_array = np.zeros((h, w, 3), dtype=np.uint8)
        if i % 5 == 0: img_array[:, :] = color_rgb
        elif i % 5 == 1: img_array[:, :] = color_rgb; img_array[60:100, 40:184] = (255, 255, 255)
        elif i % 5 == 2: img_array[:, :] = color_rgb; yy, xx = np.ogrid[:h, :w]; mask = (xx - w//2)**2 + (yy - h//2)**2 < (60)**2; img_array[mask] = (255, 255, 255)
        elif i % 5 == 3:
            for row in range(h):
                ratio = row / h; img_array[row, :] = tuple(int(c * (1 - ratio) + 255 * ratio) for c in color_rgb)
        else:
            img_array[:, :] = color_rgb
            for row in range(0, h, 30): img_array[row:row+10, :] = (255, 255, 255)
        img = Image.fromarray(img_array, "RGB")
        samples.append({"image": img, "caption": caption})
    return samples


def load_dataset(processor, max_length=1024, max_samples=500):
    try:
        from datasets import load_dataset as hf_load
        from PIL import Image
        ds = hf_load("HuggingFaceM4/ChartQA", split="train", streaming=True)
        samples = []; count = 0
        for item in ds:
            img = item["image"].convert("RGB")
            w, h = img.size
            if max(w, h) > 800: continue
            if w > 448 or h > 448:
                scale = 448 / max(w, h)
                img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
            query = item["query"]; label = item["label"]
            answer = label[0] if isinstance(label, list) and label else str(label)
            samples.append({"image": img, "query": query, "answer": answer})
            count += 1
            if count >= max_samples: break
        print(f"[Data] Loaded {len(samples)} ChartQA samples (filtered, resized to ≤448)")
    except Exception as e:
        print(f"[Data] ChartQA load failed ({e}), using synthetic")
        samples = _make_synthetic_multimodal_dataset(max_samples)
        print(f"[Data] Generated {len(samples)} synthetic samples")

    class MultiModalDataset(torch.utils.data.Dataset):
        def __init__(self, samples, processor, max_length):
            self.samples = samples; self.processor = processor; self.max_length = max_length

        def __len__(self): return len(self.samples)

        def __getitem__(self, idx):
            s = self.samples[idx]
            query = s.get("query", "Describe this image.")
            answer = s.get("answer", s.get("caption", "unknown"))
            messages = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": f"Answer: {query}"}]},
                        {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = self.processor(text=[text], images=[s["image"]], return_tensors="pt", padding=False)
            input_ids = inputs["input_ids"][0]
            labels = input_ids.clone()
            labels[:] = -100
            try:
                tok_ids = self.processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
                ids_list = input_ids.tolist()
                for i in range(len(ids_list) - len(tok_ids), -1, -1):
                    if ids_list[i:i + len(tok_ids)] == tok_ids:
                        labels[i + len(tok_ids):] = input_ids[i + len(tok_ids):]; break
            except Exception: pass
            labels[inputs["attention_mask"][0] == 0] = -100
            return {"input_ids": input_ids, "attention_mask": inputs["attention_mask"][0],
                    "pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"], "labels": labels}

    return MultiModalDataset(samples, processor, max_length)


def _multimodal_collate(batch):
    collated = {}
    for key in ["input_ids", "attention_mask", "labels"]:
        collated[key] = torch.stack([item[key] for item in batch])
    for key in ["pixel_values", "image_grid_thw"]:
        collated[key] = torch.cat([item[key] for item in batch], dim=0) if batch[0][key] is not None else None
    return collated


# ---------------------------------------------------------------------------
# Causal mask helper
# ---------------------------------------------------------------------------

def _make_causal_mask(attention_mask, dtype_hint, seq_len):
    bsz = attention_mask.shape[0]; device = attention_mask.device
    mask_dtype = dtype_hint if dtype_hint.is_floating_point else torch.float32
    finfo_min = torch.finfo(mask_dtype).min
    padding_mask = attention_mask[:, None, None, :].to(mask_dtype)
    one = torch.tensor(1.0, dtype=mask_dtype, device=device)
    min_val = torch.tensor(finfo_min, dtype=mask_dtype, device=device)
    padding_mask = (one - padding_mask) * min_val
    causal_mask = torch.full((seq_len, seq_len), min_val.item(), device=device, dtype=mask_dtype)
    causal_mask = torch.triu(causal_mask, diagonal=1)
    causal_mask = causal_mask[None, None, :, :].expand(bsz, 1, -1, -1)
    return causal_mask + padding_mask


# ---------------------------------------------------------------------------
# MoE Forward Pass
# ---------------------------------------------------------------------------

def _moe_model_forward(model, input_ids, attention_mask, labels, pixel_values=None, image_grid_thw=None):
    vl_model = model
    while hasattr(vl_model, 'model') and not hasattr(vl_model, 'visual'):
        vl_model = vl_model.model
    language_model = vl_model.language_model
    bsz, seq_len = input_ids.shape

    pooler_output = None
    deepstack_features = None
    if pixel_values is not None and image_grid_thw is not None:
        vision_outputs = vl_model.visual(pixel_values, image_grid_thw)
        pooler_output = vision_outputs.pooler_output
        deepstack_features = vision_outputs.deepstack_features

    hidden_states = language_model.embed_tokens(input_ids) if hasattr(language_model, 'embed_tokens') else language_model.get_input_embeddings()(input_ids)

    if pooler_output is not None:
        visual_pos_masks_2d = (input_ids == vl_model.config.image_token_id)
        hidden_states = hidden_states.view(bsz * seq_len, -1)
        new_hidden = hidden_states.clone()
        new_hidden[visual_pos_masks_2d.view(-1)] = pooler_output.to(dtype=hidden_states.dtype, device=hidden_states.device)
        hidden_states = new_hidden.view(bsz, seq_len, -1)

    position_ids = torch.arange(seq_len, device=input_ids.device).view(1, -1).expand(bsz, -1)
    position_embeddings = language_model.rotary_emb(hidden_states, position_ids)
    causal_mask_4d = _make_causal_mask(attention_mask, hidden_states.dtype, seq_len)

    total_lb_loss = 0.0
    for layer_idx, layer in enumerate(language_model.layers):
        if isinstance(layer, MoEQwen3VLDecoderLayer):
            hidden_states, lb_loss = layer(hidden_states, position_embeddings=position_embeddings, attention_mask=causal_mask_4d)
            total_lb_loss += lb_loss
        else:
            hidden_states = layer(hidden_states, position_embeddings=position_embeddings, attention_mask=causal_mask_4d)

        if deepstack_features is not None and layer_idx < len(deepstack_features):
            hidden_states = hidden_states.clone()
            hs_flat = hidden_states.view(bsz * seq_len, -1)
            hs_flat[visual_pos_masks_2d.view(-1)] += deepstack_features[layer_idx].to(dtype=hidden_states.dtype, device=hidden_states.device)
            hidden_states = hs_flat.view(bsz, seq_len, -1)

    if hasattr(language_model, 'norm'):
        hidden_states = language_model.norm(hidden_states)
    lm_head = model.lm_head if hasattr(model, 'lm_head') else vl_model.lm_head if hasattr(vl_model, 'lm_head') else language_model.get_output_embeddings()
    logits = lm_head(hidden_states)

    loss = None
    if labels is not None:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

    return {"loss": loss, "logits": logits, "lb_loss": total_lb_loss}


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
    model.eval()
    total_loss = 0.0; num_batches = 0
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device); attention_mask_batch = batch["attention_mask"].to(device); labels = batch["labels"].to(device)
        pixel_values = batch.get("pixel_values"); image_grid_thw = batch.get("image_grid_thw")
        if pixel_values is not None: pixel_values = pixel_values.to(device)
        if image_grid_thw is not None: image_grid_thw = image_grid_thw.to(device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")):
            outputs = _moe_model_forward(model, input_ids, attention_mask_batch, labels, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
            total_loss += outputs["loss"].item(); num_batches += 1
    model.train()
    return total_loss / max(1, num_batches)


# ---------------------------------------------------------------------------
# Training Args
# ---------------------------------------------------------------------------

@dataclass
class TrainingArgs:
    model_name: str = "/home/tan0118/Qwen3-VL-2B-Instruct"
    n_experts: int = 2
    top_k: int = 1
    lb_coef: float = 0.01
    precision: str = "fp16"
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 8; lora_alpha: int = 16; lora_dropout: float = 0.05
    output_dir: str = "./mot_qwen3vl_moe_output"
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
    print(f"[Config] MoE: n_experts={args.n_experts}, top_k={args.top_k}, lb_coef={args.lb_coef}")

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)

    print(f"\n[Step 1/4] Loading model & processor...")
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=compute_dtype, trust_remote_code=True, device_map=None)
    if args.gradient_checkpointing: model.gradient_checkpointing_enable()

    print("\n[Step 2/4] Converting to MoE...")
    model = convert_qwen3vl_to_moe(model, n_experts=args.n_experts, top_k=args.top_k)
    if args.gradient_checkpointing: model.gradient_checkpointing_enable()

    if args.use_lora:
        print("\n[Step 3/4] Applying LoRA...")
        model = apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    else:
        for param in model.parameters(): param.requires_grad = True

    model = model.to(device); model.train()

    print("\n[Step 4/4] Loading dataset & training...")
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
            input_ids = batch["input_ids"].to(device); attention_mask_batch = batch["attention_mask"].to(device); labels = batch["labels"].to(device)
            pixel_values = batch.get("pixel_values"); image_grid_thw = batch.get("image_grid_thw")
            if pixel_values is not None: pixel_values = pixel_values.to(device)
            if image_grid_thw is not None: image_grid_thw = image_grid_thw.to(device)

            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")):
                outputs = _moe_model_forward(model, input_ids, attention_mask_batch, labels, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
                loss = (outputs["loss"] + args.lb_coef * outputs["lb_loss"]) / args.gradient_accumulation_steps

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
    print(f"\n+ Training complete. Model saved to {final_dir}")

    val_loss_after = evaluate(model, val_loader, args, device)
    print(f"\n[Eval] Final Val Loss: {val_loss_after:.4f}")
    delta = val_loss_before - val_loss_after
    print(f"[Eval] Val Loss improvement: {delta:+.4f} ({100*delta/val_loss_before:+.1f}%)")
    elapsed_min = (time.time() - start_time) / 60
    print(f"  Total time: {elapsed_min:.1f} min")


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL Mixture-of-Experts Baseline")
    parser.add_argument("--n_experts", type=int, default=2); parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--lb_coef", type=float, default=0.01); parser.add_argument("--precision", type=str, default="fp16")
    parser.add_argument("--no_grad_ckpt", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--no_lora", action="store_false", dest="use_lora")
    parser.add_argument("--lora_r", type=int, default=8); parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=1); parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4); parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--max_train_samples", type=int, default=50); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./mot_qwen3vl_moe_output")
    raw_args = parser.parse_args()
    return TrainingArgs(**{k: v for k, v in vars(raw_args).items() if hasattr(TrainingArgs, k)})


if __name__ == "__main__":
    main(parse_args())
