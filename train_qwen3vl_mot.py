#!/usr/bin/env python3
"""
Qwen3-VL-2B Mixture-of-Transformers (MoT) Fine-Tuning
======================================================

Adapts the MoT architecture (modality-aware sparsity in FFN + Attention)
onto Qwen3-VL-2B for memory-efficient fine-tuning.

MoT Architecture Recap (from paper):
  - Each modality gets its own FFN expert (67% of non-embedding params)
  - Each modality gets its own Q/K/V/O attention projections + q_norm/k_norm
  - Global self-attention across all modalities
  - Modality-specific RMSNorm layers

Key Differences from Qwen2 MoT:
  - Qwen3-VL text attention has built-in q_norm/k_norm (RMSNorm on head_dim)
  - Position embeddings are pre-computed at model level (not inside attention)
  - DeepStack: vision features injected into specific decoder layers
  - Model structure: Qwen3VLForConditionalGeneration → .model → .language_model.layers

Memory Budget (16GB VRAM, single GPU):
  +------------------------------+----------+----------+
  | Mode                         | VRAM     | Feasible |
  +------------------------------+----------+----------+
  | LoRA + fp16 + grad_ckpt     | ~6 GB    | yes      |
  | LoRA + fp32                  | ~10 GB   | yes      |
  | Full ft + fp16 + grad_ckpt  | ~15 GB   | tight    |
  | Full ft + fp32               | ~22 GB   | no       |
  +------------------------------+----------+----------+

Quick Start:
  # Minimal (fits 6GB):
  python train_qwen3vl_mot.py

  # With shape logging (first step only):
  python train_qwen3vl_mot.py --verbose --verbose_max_steps 1

  # fp32 LoRA:
  python train_qwen3vl_mot.py --precision fp32 --lora_r 16 --lora_alpha 32

  # Full fine-tuning:
  python train_qwen3vl_mot.py --no_lora --precision fp16 --gradient_checkpointing

Dependencies:
  pip install torch transformers datasets peft accelerate bitsandbytes
  # Qwen3-VL requires transformers >= 4.57.0
  pip install git+https://github.com/huggingface/transformers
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
# MoT Utility: merge_modalities
# ---------------------------------------------------------------------------


def merge_modalities(
    expert_outputs: List[torch.Tensor],
    modality_masks: List[torch.Tensor],
) -> torch.Tensor:
    """Merge modality-specific outputs into a unified tensor.

    Args:
        expert_outputs: List of [n_tokens_i, D] tensors, one per modality.
        modality_masks:  List of [bsz * seq_len] boolean masks, one per modality.
    Returns:
        Merged [bsz * seq_len, D] tensor in original sequence order.
    """
    if len(expert_outputs) == 1:
        return expert_outputs[0]

    total_tokens = modality_masks[0].shape[0]
    dim = expert_outputs[0].shape[-1]

    merged = torch.empty(
        total_tokens, dim,
        dtype=expert_outputs[0].dtype,
        device=expert_outputs[0].device,
    )
    for i in range(len(expert_outputs)):
        merged[modality_masks[i]] = expert_outputs[i]
    return merged


# ---------------------------------------------------------------------------
# MoT FFN: modality-specific SwiGLU MLPs (wraps Qwen3VLTextMLP)
# ---------------------------------------------------------------------------


class MoTQwen3VLFFN(nn.Module):
    """Modality-untied FFN for Qwen3-VL.

    Creates n_modalities independent copies of Qwen3VLTextMLP (SwiGLU structure:
    gate_proj, up_proj, down_proj), plus per-modality RMSNorm after each expert.
    """

    def __init__(self, base_mlp: nn.Module, n_modalities: int = 2, verbose: bool = False):
        super().__init__()
        self.n_modalities = n_modalities
        self.verbose = verbose

        self.experts = nn.ModuleList([
            copy.deepcopy(base_mlp) for _ in range(n_modalities)
        ])

        hidden_size = base_mlp.hidden_size
        base_dtype = next(base_mlp.gate_proj.parameters()).dtype
        base_device = next(base_mlp.gate_proj.parameters()).device
        self.expert_norms = nn.ModuleList([
            nn.RMSNorm(hidden_size, eps=1e-6).to(dtype=base_dtype, device=base_device)
            for _ in range(n_modalities)
        ])

        if self.verbose:
            self._log_weight_shapes()

    def _log_weight_shapes(self):
        print(f"\n{'='*60}")
        print(f"[MoT-FFN] Layer with n_modalities={self.n_modalities}")
        for i, expert in enumerate(self.experts):
            print(f"[MoT-FFN]   Expert[{i}] FFN weight shapes:")
            for name, param in expert.named_parameters():
                print(f"[MoT-FFN]     {name}: {list(param.shape)}")
            if hasattr(self.expert_norms[i], 'weight'):
                print(f"[MoT-FFN]     norm[{i}].weight: {list(self.expert_norms[i].weight.shape)}")
        print(f"{'='*60}\n")

    def forward(
        self,
        hidden_states: torch.Tensor,
        modality_masks: List[torch.Tensor],
    ) -> torch.Tensor:
        if self.verbose:
            print("[MoT-FFN] ── FFN Forward ──")
            print(f"[MoT-FFN]   input: {list(hidden_states.shape)}  (dtype={hidden_states.dtype})")

        expert_outputs: List[torch.Tensor] = []
        for i in range(self.n_modalities):
            mask = modality_masks[i]
            n_tokens = mask.sum().item()
            if self.verbose:
                print(f"[MoT-FFN]   modality[{i}]: n_tokens={n_tokens}/{mask.numel()}")

            if n_tokens == 0:
                expert_outputs.append(
                    torch.empty(0, hidden_states.shape[-1],
                                dtype=hidden_states.dtype, device=hidden_states.device)
                )
                continue
            x_i = hidden_states[mask]
            if self.verbose:
                print(f"[MoT-FFN]     expert[{i}] input: {list(x_i.shape)}")
            x_i = self.experts[i](x_i)
            if self.verbose:
                print(f"[MoT-FFN]     expert[{i}] output (after SwiGLU): {list(x_i.shape)}")
            x_i = self.expert_norms[i](x_i)
            if self.verbose:
                print(f"[MoT-FFN]     expert[{i}] output (after norm): {list(x_i.shape)}")
            expert_outputs.append(x_i)

        merged = merge_modalities(expert_outputs, modality_masks)
        if self.verbose:
            print(f"[MoT-FFN]   merged output: {list(merged.shape)}")
        return merged


# ---------------------------------------------------------------------------
# MoT Attention: modality-specific Q/K/V/O projections + built-in q_norm/k_norm
# ---------------------------------------------------------------------------


class MoTQwen3VLAttention(nn.Module):
    """Modality-untied Attention for Qwen3-VL.

    Each modality has independent q_proj, k_proj, v_proj, o_proj AND
    q_norm, k_norm (built-in RMSNorm on head_dim in Qwen3-VL).

    Position embeddings (cos, sin) are received from outside (pre-computed
    by Qwen3VLTextModel.rotary_emb), NOT computed internally.

    The attention computation (RoPE, GQA, scaled dot-product) is shared
    and operates globally over all tokens.
    """

    def __init__(self, base_attn: nn.Module, layer_idx: int, n_modalities: int = 2, verbose: bool = False):
        super().__init__()
        self.n_modalities = n_modalities
        self.layer_idx = layer_idx
        self.verbose = verbose

        cfg = base_attn.config
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.head_dim = base_attn.head_dim
        self.num_key_value_groups = base_attn.num_key_value_groups
        self.scaling = base_attn.scaling
        self.attention_dropout = base_attn.attention_dropout
        self.is_causal = base_attn.is_causal
        self.attention_bias = cfg.attention_bias

        self.q_projs = nn.ModuleList([
            copy.deepcopy(base_attn.q_proj) for _ in range(n_modalities)
        ])
        self.k_projs = nn.ModuleList([
            copy.deepcopy(base_attn.k_proj) for _ in range(n_modalities)
        ])
        self.v_projs = nn.ModuleList([
            copy.deepcopy(base_attn.v_proj) for _ in range(n_modalities)
        ])
        self.o_projs = nn.ModuleList([
            copy.deepcopy(base_attn.o_proj) for _ in range(n_modalities)
        ])

        # Qwen3-VL has built-in q_norm and k_norm (RMSNorm on head_dim)
        self.q_norms = nn.ModuleList([
            copy.deepcopy(base_attn.q_norm) for _ in range(n_modalities)
        ])
        self.k_norms = nn.ModuleList([
            copy.deepcopy(base_attn.k_norm) for _ in range(n_modalities)
        ])

        base_dtype = next(base_attn.q_proj.parameters()).dtype
        base_device = next(base_attn.q_proj.parameters()).device
        self.expert_norms = nn.ModuleList([
            nn.RMSNorm(self.hidden_size, eps=1e-6).to(dtype=base_dtype, device=base_device)
            for _ in range(n_modalities)
        ])

        if self.verbose:
            self._log_weight_shapes()

    def _log_weight_shapes(self):
        print(f"\n{'='*60}")
        print(f"[MoT-Attn] Layer {self.layer_idx}, n_modalities={self.n_modalities}")
        print(f"[MoT-Attn]   hidden_size={self.hidden_size}, num_heads={self.num_heads}, "
              f"num_kv_heads={self.num_key_value_heads}, head_dim={self.head_dim}")

        for i in range(self.n_modalities):
            proj_map = {
                "q_proj": self.q_projs[i],
                "k_proj": self.k_projs[i],
                "v_proj": self.v_projs[i],
                "o_proj": self.o_projs[i],
            }
            for name, proj in proj_map.items():
                w = proj.weight
                print(f"[MoT-Attn]   modality[{i}] {name}.weight: {list(w.shape)}  (dtype={w.dtype})")
            print(f"[MoT-Attn]   modality[{i}] q_norm.weight: {list(self.q_norms[i].weight.shape)}")
            print(f"[MoT-Attn]   modality[{i}] k_norm.weight: {list(self.k_norms[i].weight.shape)}")
            if hasattr(self.expert_norms[i], 'weight'):
                print(f"[MoT-Attn]   modality[{i}] norm.weight: {list(self.expert_norms[i].weight.shape)}")
        print(f"{'='*60}\n")

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        modality_masks: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, None]:
        bsz, q_len, _ = hidden_states.shape

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}] ══ Attention Forward (layer {self.layer_idx}) ══")
            print(f"[MoT-Attn{self.layer_idx}]   input: {list(hidden_states.shape)}  "
                  f"(bsz={bsz}, seq_len={q_len}, dtype={hidden_states.dtype})")

        modality_masks_2d = [m.view(bsz, q_len) for m in modality_masks]
        cos, sin = position_embeddings

        # --- 1. Modality-specific Q/K/V projections + q_norm/k_norm ---
        q_list, k_list, v_list = [], [], []
        for i in range(self.n_modalities):
            mask_2d = modality_masks_2d[i]
            n_tokens = mask_2d.sum().item()
            if self.verbose:
                print(f"[MoT-Attn{self.layer_idx}]   modality[{i}] mask: n_tokens={n_tokens}/{bsz * q_len}")

            if n_tokens == 0:
                q_list.append(torch.empty(0, self.num_heads * self.head_dim,
                                          dtype=hidden_states.dtype, device=hidden_states.device))
                k_list.append(torch.empty(0, self.num_key_value_heads * self.head_dim,
                                          dtype=hidden_states.dtype, device=hidden_states.device))
                v_list.append(torch.empty(0, self.num_key_value_heads * self.head_dim,
                                          dtype=hidden_states.dtype, device=hidden_states.device))
                continue

            h_modality = hidden_states[mask_2d]
            n_mod_tokens = h_modality.shape[0]

            q_i = self.q_projs[i](h_modality)
            q_i = q_i.view(n_mod_tokens, self.num_heads, self.head_dim)
            q_i = self.q_norms[i](q_i)
            q_i = q_i.view(n_mod_tokens, -1)

            k_i = self.k_projs[i](h_modality)
            k_i = k_i.view(n_mod_tokens, self.num_key_value_heads, self.head_dim)
            k_i = self.k_norms[i](k_i)
            k_i = k_i.view(n_mod_tokens, -1)

            v_i = self.v_projs[i](h_modality)

            q_list.append(q_i)
            k_list.append(k_i)
            v_list.append(v_i)

            if self.verbose:
                print(f"[MoT-Attn{self.layer_idx}]     q_proj[{i}]+q_norm → Q: {list(q_i.shape)}  "
                      f"(n_tokens={n_mod_tokens}, dim={self.num_heads * self.head_dim})")
                print(f"[MoT-Attn{self.layer_idx}]     k_proj[{i}]+k_norm → K: {list(k_i.shape)}  "
                      f"(dim={self.num_key_value_heads * self.head_dim})")
                print(f"[MoT-Attn{self.layer_idx}]     v_proj[{i}] → V: {list(v_i.shape)}")

        # --- 2. Merge back into full sequence order ---
        query_states = merge_modalities(q_list, modality_masks)
        key_states = merge_modalities(k_list, modality_masks)
        value_states = merge_modalities(v_list, modality_masks)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   after merge Q: {list(query_states.shape)}")
            print(f"[MoT-Attn{self.layer_idx}]   after merge K: {list(key_states.shape)}")
            print(f"[MoT-Attn{self.layer_idx}]   after merge V: {list(value_states.shape)}")

        # --- 3. Reshape for multi-head attention ---
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   after reshape + transpose:")
            print(f"[MoT-Attn{self.layer_idx}]     Q: {list(query_states.shape)}  (num_heads={self.num_heads})")
            print(f"[MoT-Attn{self.layer_idx}]     K: {list(key_states.shape)}  (num_kv_heads={self.num_key_value_heads})")
            print(f"[MoT-Attn{self.layer_idx}]     V: {list(value_states.shape)}")

        # --- 4. Apply rotary position embeddings ---
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # --- 5. GQA: repeat key-value heads ---
        key_states = _repeat_kv(key_states, self.num_key_value_groups)
        value_states = _repeat_kv(value_states, self.num_key_value_groups)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   GQA repeat: K → {list(key_states.shape)}, V → {list(value_states.shape)}")

        # --- 6. Global scaled dot-product attention ---
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=self.is_causal and attention_mask is None,
        )

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   global attention output: {list(attn_output.shape)}")

        # --- 7. Reshape back: merge heads → [bsz, q_len, D] ---
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, -1)
        attn_output_flat = attn_output.view(bsz * q_len, -1)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   after reshape back (flat): {list(attn_output_flat.shape)}")

        # --- 8. Modality-specific output projection + normalization ---
        o_list: List[torch.Tensor] = []
        for i in range(self.n_modalities):
            mask = modality_masks[i]
            n_tokens = mask.sum().item()
            if n_tokens == 0:
                o_list.append(torch.empty(0, self.hidden_size,
                                          dtype=attn_output_flat.dtype, device=attn_output_flat.device))
                if self.verbose:
                    print(f"[MoT-Attn{self.layer_idx}]   modality[{i}] o_proj: 0 tokens, skipped")
                continue
            tokens = attn_output_flat[mask]
            tokens_o = self.o_projs[i](tokens)
            tokens_n = self.expert_norms[i](tokens_o)
            o_list.append(tokens_n)

            if self.verbose:
                print(f"[MoT-Attn{self.layer_idx}]   modality[{i}] o_proj[{i}] → {list(tokens_o.shape)}  "
                      f"→ norm[{i}] → {list(tokens_n.shape)}")

        # --- 9. Merge outputs back to original sequence order ---
        merged = merge_modalities(o_list, modality_masks)
        merged = merged.view(bsz, q_len, -1)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   final output: {list(merged.shape)}")
            print(f"[MoT-Attn{self.layer_idx}] {'═'*40}")

        return merged, None


# ---------------------------------------------------------------------------
# Rotary embedding & GQA helpers (replicated from Qwen3-VL internals)
# ---------------------------------------------------------------------------


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


# ---------------------------------------------------------------------------
# MoT Decoder Layer: replaces Qwen3VLTextDecoderLayer.self_attn and .mlp
# ---------------------------------------------------------------------------


class MoTQwen3VLDecoderLayer(nn.Module):
    """Qwen3-VL decoder layer with MoT-ized attention and FFN.

    Wraps a standard Qwen3VLTextDecoderLayer, replacing self_attn and mlp with
    modality-untied versions while preserving input_layernorm and
    post_attention_layernorm from the original layer.

    Passes position_embeddings through to MoT attention (Qwen3-VL convention).
    """

    def __init__(
        self,
        base_layer: nn.Module,
        layer_idx: int,
        n_modalities: int = 2,
        mot_attention: bool = True,
        mot_ffn: bool = True,
        verbose: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_modalities = n_modalities
        self.verbose = verbose

        self.input_layernorm = base_layer.input_layernorm
        self.post_attention_layernorm = base_layer.post_attention_layernorm

        if mot_attention and hasattr(base_layer, 'self_attn'):
            self.self_attn = MoTQwen3VLAttention(
                base_layer.self_attn, layer_idx, n_modalities, verbose=verbose
            )
        else:
            self.self_attn = base_layer.self_attn

        if mot_ffn and hasattr(base_layer, 'mlp'):
            self.mlp = MoTQwen3VLFFN(base_layer.mlp, n_modalities, verbose=verbose)
        else:
            self.mlp = base_layer.mlp

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        modality_masks: List[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}] ┌─ Decoder Layer {self.layer_idx} ─┐")
            print(f"[MoT-Layer{self.layer_idx}]   input: {list(hidden_states.shape)}")

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after input_layernorm: {list(hidden_states.shape)}  "
                  f"(norm type: {type(self.input_layernorm).__name__})")

        if isinstance(self.self_attn, MoTQwen3VLAttention):
            attn_out, _ = self.self_attn(
                hidden_states, position_embeddings, attention_mask, modality_masks
            )
        else:
            attn_out, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                **kwargs,
            )
        hidden_states = residual + attn_out

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after attention + residual: {list(hidden_states.shape)}")

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after post_attention_layernorm: {list(hidden_states.shape)}  "
                  f"(norm type: {type(self.post_attention_layernorm).__name__})")

        if isinstance(self.mlp, MoTQwen3VLFFN):
            bsz, seq_len, dim = hidden_states.shape
            hidden_states_flat = hidden_states.view(bsz * seq_len, dim)
            ffn_out = self.mlp(hidden_states_flat, modality_masks)
            ffn_out = ffn_out.view(bsz, seq_len, dim)
        else:
            ffn_out = self.mlp(hidden_states)
        hidden_states = residual + ffn_out

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after FFN + residual: {list(hidden_states.shape)}")
            print(f"[MoT-Layer{self.layer_idx}] └{'─'*30}┘")

        return hidden_states


# ---------------------------------------------------------------------------
# Model Conversion: Qwen3VLForConditionalGeneration → MoT-Qwen3-VL
# ---------------------------------------------------------------------------


def convert_qwen3vl_to_mot(
    model: nn.Module,
    n_modalities: int = 2,
    mot_attention: bool = True,
    mot_ffn: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """Replace every Qwen3VLTextDecoderLayer with a MoTQwen3VLDecoderLayer.

    Navigates: model → model.model → model.model.language_model.layers

    Args:
        model: Qwen3VLForConditionalGeneration from HuggingFace transformers.
        n_modalities: Number of modality experts (default 2).
        mot_attention: Enable MoT for attention projections.
        mot_ffn: Enable MoT for FFN.
        verbose: Print conversion progress AND enable per-layer shape logging.

    Returns:
        Model with MoT-ized layers (in-place modification).
    """
    # Navigate to the language model layers
    # Qwen3VLForConditionalGeneration.model is Qwen3VLModel
    # Qwen3VLModel.language_model is Qwen3VLTextModel
    # Qwen3VLTextModel.layers contains Qwen3VLTextDecoderLayer
    vl_model = model if hasattr(model, 'visual') else model
    if not hasattr(vl_model, 'visual'):
        vl_model = vl_model.model  # unwrap PeftModel or wrapper

    language_model = vl_model.language_model
    layers = language_model.layers
    num_layers = len(layers)

    if verbose:
        attn_flag = "+" if mot_attention else "-"
        ffn_flag = "+" if mot_ffn else "-"
        print(f"\n[MoT Conversion] n_modalities={n_modalities}, "
              f"attention={attn_flag}, ffn={ffn_flag}")
        print(f"[MoT Conversion] Converting {num_layers} decoder layers...")

    for idx, layer in enumerate(layers):
        layers[idx] = MoTQwen3VLDecoderLayer(
            base_layer=layer,
            layer_idx=idx,
            n_modalities=n_modalities,
            mot_attention=mot_attention,
            mot_ffn=mot_ffn,
            verbose=verbose,
        )
        if verbose and (idx == 0 or idx == num_layers - 1):
            print(f"  Layer {idx}: converted")

    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[MoT Conversion] Done. Total params: {total_params/1e9:.2f}B, "
              f"Trainable: {trainable_params/1e6:.1f}M\n")

    return model


# ---------------------------------------------------------------------------
# Modality Mask Generation
# ---------------------------------------------------------------------------


def create_modality_masks(
    input_ids: torch.Tensor,
    n_modalities: int = 2,
    strategy: str = "alternate",
    image_token_id: Optional[int] = None,
) -> List[torch.Tensor]:
    """Generate modality routing masks for a batch of token sequences.

    Two modes:
    1. **real multimodal**: When image_token_id is provided, modality[0] = text tokens,
       modality[1] = image tokens (input_ids == image_token_id). For n_modalities > 2,
       remaining modalities get empty masks.
    2. **synthetic**: When image_token_id is None, uses positional strategy
       ("alternate", "first_half", "random") to assign tokens.

    Args:
        input_ids: Token IDs [bsz, seq_len].
        n_modalities: Number of modalities (default 2).
        strategy: For synthetic mode: "alternate", "first_half", or "random".
        image_token_id: For real multimodal mode: the image placeholder token ID.

    Returns:
        List of n_modalities boolean masks, each of shape [bsz * seq_len].
    """
    bsz, seq_len = input_ids.shape
    flat_ids = input_ids.flatten()

    if image_token_id is not None:
        # Real multimodal: text vs image tokens
        masks = [torch.ones(bsz * seq_len, dtype=torch.bool, device=input_ids.device)
                 for _ in range(n_modalities)]
        masks[0] = (flat_ids != image_token_id)  # modality 0 = text
        masks[1] = (flat_ids == image_token_id)  # modality 1 = image
        # Remaining modalities get empty masks
        for m in range(2, n_modalities):
            masks[m] = torch.zeros(bsz * seq_len, dtype=torch.bool, device=input_ids.device)
        return masks

    # Synthetic: positional assignment
    if strategy == "alternate":
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        assignment = positions % n_modalities
    elif strategy == "first_half":
        half = seq_len // 2
        assignment = torch.zeros(bsz, seq_len, dtype=torch.long, device=input_ids.device)
        if n_modalities >= 2:
            assignment[:, half:] = 1
    elif strategy == "random":
        g = torch.Generator(device=input_ids.device)
        g.manual_seed(42)
        assignment = torch.randint(0, n_modalities, (bsz, seq_len),
                                    generator=g, device=input_ids.device)
    else:
        raise ValueError(f"Unknown modality mask strategy: {strategy}")

    assignment_flat = assignment.flatten()
    masks = [(assignment_flat == m) for m in range(n_modalities)]
    return masks


# ---------------------------------------------------------------------------
# Multimodal Dataset Loading
# ---------------------------------------------------------------------------


def _make_synthetic_multimodal_dataset(num_samples: int = 50):
    """Create a tiny synthetic multimodal dataset with PIL images.

    Each sample is a solid-color image with a descriptive caption.
    Uses numpy for image generation - no external image downloads needed.

    Returns:
        List of dicts with keys: "image" (PIL.Image), "caption" (str).
    """
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        raise ImportError("Synthetic multimodal dataset requires PIL: pip install Pillow")

    colors = {
        "red": (220, 50, 50),
        "blue": (50, 50, 220),
        "green": (50, 180, 50),
        "yellow": (230, 230, 50),
        "purple": (150, 50, 180),
        "orange": (240, 140, 50),
        "pink": (240, 150, 180),
        "cyan": (50, 200, 200),
        "brown": (150, 100, 70),
        "gray": (140, 140, 140),
    }
    objects = [
        "a solid {color} square",
        "a {color} rectangle with text in the center",
        "a {color} background with a white circle",
        "a gradient from {color} to white",
        "a {color} image with diagonal stripes",
    ]
    descriptions = [
        "This is {object}.",
        "The image shows {object}.",
        "A simple picture of {object}. The main color is {color}.",
        "You are looking at {object}. The dominant hue is {color}.",
        "An illustration: {object}. The composition uses {color} as the primary color.",
    ]

    samples = []
    for i in range(num_samples):
        color_name, color_rgb = list(colors.items())[i % len(colors)]
        obj_template = objects[i % len(objects)]
        desc_template = descriptions[i % len(descriptions)]

        obj_text = obj_template.format(color=color_name)
        caption = desc_template.format(object=obj_text, color=color_name)

        # Generate a simple image
        w, h = 224, 224
        img_array = np.zeros((h, w, 3), dtype=np.uint8)
        if i % 5 == 0:
            # Solid color
            img_array[:, :] = color_rgb
        elif i % 5 == 1:
            # Rectangle with white center text area
            img_array[:, :] = color_rgb
            img_array[60:100, 40:184] = (255, 255, 255)
        elif i % 5 == 2:
            # Color with white circle
            img_array[:, :] = color_rgb
            yy, xx = np.ogrid[:h, :w]
            mask = (xx - w//2)**2 + (yy - h//2)**2 < (60)**2
            img_array[mask] = (255, 255, 255)
        elif i % 5 == 3:
            # Gradient
            for row in range(h):
                ratio = row / h
                img_array[row, :] = tuple(int(c * (1 - ratio) + 255 * ratio) for c in color_rgb)
        else:
            # Diagonal stripes
            img_array[:, :] = color_rgb
            for row in range(0, h, 30):
                img_array[row:row+10, :] = (255, 255, 255)

        img = Image.fromarray(img_array, "RGB")
        samples.append({"image": img, "caption": caption})

    return samples


def load_multimodal_dataset(
    processor,
    max_length: int = 1024,
    max_samples: int = 2000,
):
    """Load ChartQA dataset for Qwen3-VL fine-tuning.

    Uses HuggingFaceM4/ChartQA: chart images + question + answer.
    Falls back to synthetic images if loading fails.

    Args:
        processor: Qwen3VLProcessor instance.
        max_length: Maximum token length.
        max_samples: Maximum number of training samples.

    Returns:
        torch.utils.data.Dataset yielding {"input_ids", "attention_mask",
        "pixel_values", "image_grid_thw", "labels", "image_token_id"}.
    """
    samples = []
    try:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceM4/ChartQA", split="train", streaming=False)
        max_actual = min(max_samples * 3, len(ds))  # oversample to account for filtering
        ds_subset = ds.select(range(max_actual))
        print(f"[Data] Loading ChartQA (train split, up to {max_actual} candidates)...")

        loaded = 0
        for item in ds_subset:
            img = item["image"].convert("RGB")
            w, h = img.size
            # Skip very large images to keep sequence length manageable
            if max(w, h) > 800:
                continue
            # Resize if needed
            if max(w, h) > 448:
                ratio = 448.0 / max(w, h)
                img = img.resize((int(w * ratio), int(h * ratio)))
            query = item["query"]
            label = item["label"] if item["label"] else ["unknown"]
            answer = label[0] if isinstance(label, list) else str(label)
            samples.append({"image": img, "query": query, "answer": answer})
            loaded += 1
            if loaded >= max_samples:
                break
        print(f"[Data] Loaded {loaded} samples from ChartQA (filtered: max dim 800, resized to 448)")
    except Exception as e:
        print(f"[Data] ChartQA load failed ({e}), using synthetic images")
        samples = _make_synthetic_multimodal_dataset(max_samples)

    def _find_assistant_start(input_ids, tokenizer):
        try:
            tok_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            ids_list = input_ids.tolist()
            for i in range(len(ids_list) - len(tok_ids), -1, -1):
                if ids_list[i:i + len(tok_ids)] == tok_ids:
                    return i + len(tok_ids)
        except Exception:
            pass
        return None

    class MultimodalDataset(torch.utils.data.Dataset):
        def __init__(self, samples, processor, max_length, image_token_id):
            self.samples = samples
            self.processor = processor
            self.max_length = max_length
            self.image_token_id = image_token_id

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            s = self.samples[idx]
            image = s["image"]
            query = s.get("query", "Describe this image.")
            answer = s.get("answer", s.get("caption", "unknown"))

            # Format as Qwen3-VL conversation
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": f"Answer the question based on the chart: {query}"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer}],
                },
            ]

            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = self.processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding=False,
                max_length=512,
                truncation=True,
            )

            input_ids = inputs["input_ids"][0]
            labels = input_ids.clone()
            # Mask user input (everything before the assistant response), keep only completion
            # Find the assistant turn: after the last "assistant" marker in the template
            labels[:] = -100  # mask all by default; we'll unmask the completion part
            # Simple heuristic: find where the assistant response begins
            # (In Qwen3-VL template, assistant turn is the last part of the sequence)
            assistant_start = self._find_assistant_start(input_ids)
            if assistant_start is not None:
                labels[assistant_start:] = input_ids[assistant_start:]
            labels[inputs["attention_mask"][0] == 0] = -100

            return {
                "input_ids": input_ids,
                "attention_mask": inputs["attention_mask"][0],
                "pixel_values": inputs["pixel_values"],
                "image_grid_thw": inputs["image_grid_thw"],
                "labels": labels,
                "image_token_id": self.image_token_id,
            }

        def _find_assistant_start(self, input_ids):
            """Find where the assistant response starts in the tokenized sequence.

            Qwen3-VL chat template marks assistant turns with specific tokens.
            We look for the last occurrence of the assistant header tokens.
            """
            # The assistant role start is typically "<|im_start|>assistant\n"
            # Search for the token sequence that marks the last assistant turn
            try:
                assistant_str = "<|im_start|>assistant\n"
                token_ids = self.processor.tokenizer.encode(assistant_str, add_special_tokens=False)
                # Find the last occurrence
                ids_list = input_ids.tolist()
                # Search backwards
                for i in range(len(ids_list) - len(token_ids), -1, -1):
                    if ids_list[i:i + len(token_ids)] == token_ids:
                        return i + len(token_ids)  # start of actual response
            except Exception:
                pass
            return None

    image_token_id = processor.image_token_id
    return MultimodalDataset(samples, processor, max_length, image_token_id)


def load_alpaca_dataset(tokenizer, max_length: int = 512, max_samples: int = 2000):
    """Load and tokenize the Alpaca instruction dataset. Falls back to dummy data."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[WARNING] `datasets` not installed. Using dummy data.")
        return _dummy_dataset(tokenizer, max_length, max_samples)
    try:
        dataset = load_dataset("tatsu-lab/alpaca", split="train")
    except Exception as e:
        print(f"[WARNING] Could not load alpaca: {e}. Using dummy data.")
        return _dummy_dataset(tokenizer, max_length, max_samples)

    def _format_and_tokenize(examples):
        texts = []
        for inst, inp, out in zip(examples["instruction"], examples["input"], examples["output"]):
            prompt = (
                f"### Instruction:\n{inst}\n### Input:\n{inp}\n### Response:\n{out}"
                if inp and inp.strip()
                else f"### Instruction:\n{inst}\n### Response:\n{out}"
            )
            texts.append(prompt)
        tokenized = tokenizer(texts, truncation=True, max_length=max_length,
                              padding="max_length", return_tensors="pt")
        tokenized["labels"] = tokenized["input_ids"].clone()
        tokenized["labels"][tokenized["attention_mask"] == 0] = -100
        return tokenized

    dataset = dataset.select(range(min(max_samples, len(dataset))))
    dataset = dataset.map(_format_and_tokenize, batched=True,
                          remove_columns=dataset.column_names, desc="Tokenizing")
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


def _dummy_dataset(tokenizer, max_length: int = 128, num_samples: int = 500):
    texts = [
        "The capital of France is Paris.",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a popular programming language.",
        "The MoT architecture enables multi-modal generation.",
        "Fine-tuning LLMs requires careful memory management.",
    ] * (num_samples // 5 + 1)

    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self):
            tokenized = tokenizer(texts[:num_samples], truncation=True, max_length=max_length,
                                  padding="max_length", return_tensors="pt")
            self.input_ids = tokenized["input_ids"]
            self.attention_mask = tokenized["attention_mask"]
            self.labels = tokenized["input_ids"].clone()
            self.labels[self.attention_mask == 0] = -100

        def __len__(self):
            return len(self.input_ids)

        def __getitem__(self, idx):
            return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx],
                    "labels": self.labels[idx]}

    return DummyDataset()


# ---------------------------------------------------------------------------
# LoRA Integration
# ---------------------------------------------------------------------------


def apply_lora_to_mot_experts(
    model: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
):
    """Apply LoRA adapters to MoT expert linear layers.

    Only adds LoRA to the expert projections (q/k/v/o projs in attention,
    gate/up/down projs in FFN), not to shared parameters like norms or
    embeddings.

    Args:
        model: MoT-converted Qwen3-VL model.
        r: LoRA rank.
        alpha: LoRA scaling factor.
        dropout: LoRA dropout.
        target_modules: List of module attribute names to target.
    """
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        raise ImportError("LoRA requires `peft`. Install: pip install peft")

    for param in model.parameters():
        param.requires_grad = False

    if target_modules is None:
        target_modules = (
            r".*\.(q_projs|k_projs|v_projs|o_projs)\.\d+"
            r"|.*\.(gate_proj|up_proj|down_proj)"
        )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[LoRA] rank={r}, alpha={alpha}")
    print(f"[LoRA] Trainable: {trainable/1e6:.1f}M / {total/1e9:.2f}B "
          f"({100*trainable/total:.2f}%)")

    return model


# ---------------------------------------------------------------------------
# Training Arguments
# ---------------------------------------------------------------------------


@dataclass
class TrainingArgs:
    # Model
    model_name: str = "/home/tan0118/Qwen3-VL-2B-Instruct"
    n_modalities: int = 2
    modality_mask_strategy: str = "alternate"
    mot_attention: bool = True
    mot_ffn: bool = True

    # Precision & Memory
    precision: str = "fp16"
    gradient_checkpointing: bool = True

    # LoRA
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05

    # Training hyperparams
    output_dir: str = "./mot_qwen3vl_output"
    num_epochs: int = 9
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_length: int = 1024
    max_grad_norm: float = 1.0
    log_interval: int = 20
    eval_interval: int = 0

    # Data
    dataset_name: str = "multimodal"   # multimodal | alpaca | dummy
    max_train_samples: int = 500
    val_ratio: float = 0.1

    # Misc
    seed: int = 42
    save_steps: int = 500
    save_total_limit: int = 2
    verbose: bool = False
    verbose_max_steps: int = 1


# ---------------------------------------------------------------------------
# Custom MoT Forward Pass (Qwen3-VL adaptation, text-only + multimodal)
# ---------------------------------------------------------------------------


def _mot_model_forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    modality_masks: List[torch.Tensor],
    labels: Optional[torch.Tensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
):
    """Forward pass through the MoT-converted Qwen3-VL model.

    Two modes:
    - Text-only: pixel_values/image_grid_thw are None. Uses synthetic modality masks.
    - Multimodal: pixel_values/image_grid_thw provided. Runs vision encoder, injects
      pooler_output into embeddings, injects deepstack_features at intermediate layers.

    For multimodal mode:
      1. vision encoder → pooler_output + deepstack_features
      2. Replace image placeholder embeddings with pooler_output
      3. Run MoT layers with modality_masks
      4. After each early layer, inject deepstack visual features

    Args:
        model: MoT-converted Qwen3VLForConditionalGeneration.
        input_ids: [bsz, seq_len].
        attention_mask: [bsz, seq_len].
        modality_masks: List of [bsz * seq_len] boolean masks.
        labels: [bsz, seq_len] for loss computation.
        pixel_values: Vision encoder input (None for text-only mode).
        image_grid_thw: Grid dimensions for vision encoder.
    """
    vl_model = model
    while hasattr(vl_model, 'model') and not hasattr(vl_model, 'visual'):
        vl_model = vl_model.model

    language_model = vl_model.language_model
    bsz, seq_len = input_ids.shape

    # ---- Vision Encoder (multimodal mode only) ----
    pooler_output = None
    deepstack_features = None
    if pixel_values is not None and image_grid_thw is not None:
        vision_outputs = vl_model.visual(pixel_values, image_grid_thw)
        pooler_output = vision_outputs.pooler_output
        deepstack_features = vision_outputs.deepstack_features

    # ---- 1. Embed tokens ----
    if hasattr(language_model, 'embed_tokens'):
        hidden_states = language_model.embed_tokens(input_ids)
    else:
        hidden_states = language_model.get_input_embeddings()(input_ids)

    # ---- 2. Replace image placeholder embeddings with vision features ----
    if pooler_output is not None:
        visual_pos_masks_2d = (input_ids == vl_model.config.image_token_id)  # [bsz, seq_len]
        hidden_states = hidden_states.view(bsz * seq_len, -1)
        new_hidden = hidden_states.clone()
        new_hidden[visual_pos_masks_2d.view(-1)] = pooler_output.to(
            dtype=hidden_states.dtype, device=hidden_states.device
        )
        hidden_states = new_hidden.view(bsz, seq_len, -1)

    # ---- 3. Position IDs (MRoPE 4D format) ----
    position_ids = torch.arange(seq_len, device=input_ids.device).view(1, -1).expand(bsz, -1)
    # MRoPE: pass 2D shape [bsz, seq_len], rotary_emb expands internally to 3D [T, H, W]

    # ---- 4. Pre-compute position embeddings ----
    position_embeddings = language_model.rotary_emb(hidden_states, position_ids)

    # ---- 5. Build causal attention mask ----
    causal_mask_4d = _make_causal_mask(attention_mask, hidden_states.dtype, seq_len)

    # ---- 6. Run MoT decoder layers with DeepStack ----
    for layer_idx, layer in enumerate(language_model.layers):
        if isinstance(layer, MoTQwen3VLDecoderLayer):
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_4d,
                modality_masks=modality_masks,
            )
        else:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_4d,
            )

        # DeepStack: inject multi-level vision features into early decoder layers
        if deepstack_features is not None and layer_idx < len(deepstack_features):
            hidden_states = hidden_states.clone()
            hidden_states_flat = hidden_states.view(bsz * seq_len, -1)
            flat_vis_mask = visual_pos_masks_2d.view(-1)
            hidden_states_flat[flat_vis_mask] = (
                hidden_states_flat[flat_vis_mask] +
                deepstack_features[layer_idx].to(dtype=hidden_states.dtype, device=hidden_states.device)
            )
            hidden_states = hidden_states_flat.view(bsz, seq_len, -1)

    # ---- 7. Final layer norm ----
    if hasattr(language_model, 'norm'):
        hidden_states = language_model.norm(hidden_states)

    # ---- 8. LM head ----
    if hasattr(model, 'lm_head'):
        lm_head = model.lm_head
    elif hasattr(vl_model, 'lm_head'):
        lm_head = vl_model.lm_head
    else:
        lm_head = language_model.get_output_embeddings()

    logits = lm_head(hidden_states)

    # ---- 9. Compute loss ----
    loss = None
    if labels is not None:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    return {"loss": loss, "logits": logits}


def _make_causal_mask(
    attention_mask: torch.Tensor,
    dtype_hint: torch.dtype,
    seq_len: int,
) -> torch.Tensor:
    """Create a 4D causal attention mask from a 2D padding mask."""
    bsz = attention_mask.shape[0]
    device = attention_mask.device

    if not dtype_hint.is_floating_point:
        mask_dtype = torch.float32
    else:
        mask_dtype = dtype_hint

    finfo_min = torch.finfo(mask_dtype).min

    padding_mask = attention_mask[:, None, None, :].to(mask_dtype)
    one = torch.tensor(1.0, dtype=mask_dtype, device=device)
    min_val = torch.tensor(finfo_min, dtype=mask_dtype, device=device)
    padding_mask = (one - padding_mask) * min_val

    causal_mask = torch.full((seq_len, seq_len), min_val.item(), device=device, dtype=mask_dtype)
    causal_mask = torch.triu(causal_mask, diagonal=1)
    causal_mask = causal_mask[None, None, :, :].expand(bsz, 1, -1, -1)

    combined_mask = causal_mask + padding_mask
    return combined_mask


# ---------------------------------------------------------------------------
# Verbose Control Helper
# ---------------------------------------------------------------------------


def _disable_mot_verbose(model: nn.Module):
    """Disable verbose logging on all MoT decoder layers."""
    vl_model = model
    while hasattr(vl_model, 'model') and not hasattr(vl_model, 'visual'):
        vl_model = vl_model.model

    language_model = vl_model.language_model
    if not hasattr(language_model, 'layers'):
        return
    for layer in language_model.layers:
        if isinstance(layer, MoTQwen3VLDecoderLayer):
            layer.verbose = False
            if isinstance(layer.self_attn, MoTQwen3VLAttention):
                layer.self_attn.verbose = False
            if isinstance(layer.mlp, MoTQwen3VLFFN):
                layer.mlp.verbose = False


# ---------------------------------------------------------------------------
# Evaluation Helper
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    args: TrainingArgs,
    device: torch.device,
    is_multimodal: bool = False,
    image_token_id: Optional[int] = None,
) -> float:
    """Compute average loss on a validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask_batch = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        pixel_values = batch.get("pixel_values")
        image_grid_thw = batch.get("image_grid_thw")
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)

        modality_masks = create_modality_masks(
            input_ids,
            n_modalities=args.n_modalities,
            strategy=args.modality_mask_strategy,
            image_token_id=image_token_id if is_multimodal else None,
        )

        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")):
            outputs = _mot_model_forward(
                model, input_ids, attention_mask_batch, modality_masks, labels,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
            total_loss += outputs["loss"].item()
            num_batches += 1

    model.train()
    return total_loss / max(1, num_batches)


# ---------------------------------------------------------------------------
# Main Training Script
# ---------------------------------------------------------------------------


def main(args: TrainingArgs):
    # ---- Setup ----
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type != "cuda":
        raise RuntimeError("This script requires a CUDA-capable GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {gpu_name}, {vram_gb:.1f} GB VRAM")
    print(f"[Config] model={args.model_name}, precision={args.precision}, "
          f"lora={args.use_lora}, grad_ckpt={args.gradient_checkpointing}, "
          f"n_modalities={args.n_modalities}")

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)

    # ---- Load Tokenizer/Processor & Model ----
    print(f"\n[Step 1/5] Loading {args.model_name}...")

    try:
        from transformers import Qwen3VLForConditionalGeneration, AutoTokenizer, AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    except ImportError:
        # Fallback: load tokenizer + image processor separately to avoid
        # video processor dependency (requires torchvision)
        from transformers import Qwen3VLForConditionalGeneration, AutoTokenizer, AutoImageProcessor
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
        image_processor = AutoImageProcessor.from_pretrained(args.model_name, trust_remote_code=True)

        # Build minimal processor-like wrapper
        class _SimpleProcessor:
            def __init__(self, tok, img_proc):
                self.tokenizer = tok
                self.image_processor = img_proc
                self.image_token_id = getattr(tok, 'image_token_id', None)
                if self.image_token_id is None:
                    self.image_token_id = tok.convert_tokens_to_ids("<|image_pad|>")

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
                )

            def __call__(self, text=None, images=None, return_tensors="pt",
                         padding=False, max_length=None, truncation=False):
                result = {}
                if text is not None:
                    tok_out = self.tokenizer(
                        text, return_tensors=return_tensors,
                        padding=padding, max_length=max_length, truncation=truncation,
                    )
                    result.update(tok_out)
                if images is not None and len(images) > 0:
                    img_out = self.image_processor(images=images, return_tensors=return_tensors)
                    result["pixel_values"] = img_out["pixel_values"]
                    result["image_grid_thw"] = img_out["image_grid_thw"]
                return result

        processor = _SimpleProcessor(tokenizer, image_processor)
        print("[Data] Using SimpleProcessor (no video support)")
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    is_multimodal = (args.dataset_name == "multimodal")
    if is_multimodal:
        print(f"[Data] Multimodal mode: n_modalities={args.n_modalities} "
              f"(text + image tokens)")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
        device_map="auto" if not args.use_lora else None,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[GradCkpt] Gradient checkpointing enabled")

    # ---- Convert to MoT ----
    print("\n[Step 2/5] Converting to Mixture-of-Transformers...")
    model = convert_qwen3vl_to_mot(
        model,
        n_modalities=args.n_modalities,
        mot_attention=args.mot_attention,
        mot_ffn=args.mot_ffn,
        verbose=args.verbose,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[GradCkpt] Gradient checkpointing re-enabled after MoT conversion")

    # ---- Apply LoRA ----
    if args.use_lora:
        print("\n[Step 3/5] Applying LoRA adapters...")
        model = apply_lora_to_mot_experts(
            model,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
    else:
        print("\n[Step 3/5] Full fine-tuning mode (no LoRA).")
        for param in model.parameters():
            param.requires_grad = True

    model = model.to(device)
    model.train()

    # ---- Load Data ----
    print("\n[Step 4/5] Loading dataset...")
    use_collate_fn = None
    image_token_id = None

    if is_multimodal:
        dataset = load_multimodal_dataset(processor, args.max_length, args.max_train_samples)
        image_token_id = processor.image_token_id

        def _multimodal_collate(batch):
            """Custom collate: stacks text tensors with padding, keeps pixel_values as list."""
            collated = {}
            # Pad input_ids, attention_mask, labels to longest in batch
            max_len = max(item["input_ids"].shape[0] for item in batch)
            for key in ["input_ids", "attention_mask", "labels"]:
                padded = torch.full((len(batch), max_len),
                                    fill_value=0 if key != "labels" else -100,
                                    dtype=torch.long)
                for i, item in enumerate(batch):
                    length = item[key].shape[0]
                    padded[i, :length] = item[key]
                collated[key] = padded
            for key in ["pixel_values", "image_grid_thw"]:
                if key in batch[0] and batch[0][key] is not None:
                    collated[key] = torch.cat([item[key] for item in batch], dim=0)
                else:
                    collated[key] = None
            if "image_token_id" in batch[0]:
                collated["image_token_id"] = batch[0]["image_token_id"]
            return collated

        use_collate_fn = _multimodal_collate
    elif args.dataset_name == "alpaca":
        dataset = load_alpaca_dataset(tokenizer, args.max_length, args.max_train_samples)
    else:
        dataset = _dummy_dataset(tokenizer, args.max_length, args.max_train_samples)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=use_collate_fn,
    )

    # ---- Train/Val Split ----
    val_loader = None
    if args.val_ratio > 0 and args.val_ratio < 1:
        from torch.utils.data import random_split
        n_val = max(1, int(len(dataset) * args.val_ratio))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(args.seed)
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
            collate_fn=use_collate_fn,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=use_collate_fn,
        )
        dataloader = train_loader
        print(f"  Train/Val split: {n_train} train + {n_val} val")
    else:
        n_train = len(dataset)
        n_val = 0
    print(f"  Dataset: {len(dataset)} samples (train={n_train}, val={n_val}), "
          f"{len(dataloader)} batches/epoch "
          f"(BS={args.batch_size} x GA={args.gradient_accumulation_steps} = "
          f"effective BS={args.batch_size * args.gradient_accumulation_steps})")

    # ---- Optimizer & Scheduler ----
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = len(dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- AMP Scaler ----
    scaler = None
    if args.precision == "fp16":
        scaler = torch.amp.GradScaler("cuda")

    # ---- Initial Evaluation ----
    if val_loader is not None:
        val_loss_before = evaluate(model, val_loader, args, device,
                                    is_multimodal=is_multimodal, image_token_id=image_token_id)
        print(f"\n[Eval] Initial Val Loss (before training): {val_loss_before:.4f}")
    else:
        val_loss_before = None

    # ---- Training Loop ----
    print(f"\n[Step 5/5] Starting training ({total_steps} steps)...")
    print("=" * 60)

    global_step = 0
    total_loss = 0.0
    start_time = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.num_epochs):
        epoch_loss = 0.0
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask_batch = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Multimodal: pass vision inputs
            pixel_values = batch.get("pixel_values")
            image_grid_thw = batch.get("image_grid_thw")
            if pixel_values is not None:
                pixel_values = pixel_values.to(device)
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)

            modality_masks = create_modality_masks(
                input_ids,
                n_modalities=args.n_modalities,
                strategy=args.modality_mask_strategy,
                image_token_id=image_token_id if is_multimodal else None,
            )

            with torch.amp.autocast(
                "cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")
            ):
                outputs = _mot_model_forward(
                    model, input_ids, attention_mask_batch, modality_masks, labels,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
                loss = outputs["loss"] / args.gradient_accumulation_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            epoch_loss += loss.item() * args.gradient_accumulation_steps

            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                total_loss += epoch_loss

                if args.verbose and global_step == args.verbose_max_steps:
                    _disable_mot_verbose(model)
                    print(f"[Verbose] Shape logging disabled after {global_step} step(s).")

                if global_step % args.log_interval == 0:
                    elapsed = time.time() - start_time
                    avg_loss = total_loss / global_step if global_step > 0 else 0.0
                    lr_now = scheduler.get_last_lr()[0]
                    mem_used = torch.cuda.memory_allocated(0) / 1e9
                    mem_reserved = torch.cuda.memory_reserved(0) / 1e9
                    print(
                        f"  Step {global_step:4d}/{total_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {lr_now:.2e} | "
                        f"VRAM: {mem_used:.1f}/{mem_reserved:.1f} GB | "
                        f"Elapsed: {elapsed/60:.1f}m"
                    )

                    # ---- Evaluation ----
                    if val_loader is not None and args.eval_interval > 0 and global_step % args.eval_interval == 0:
                        val_loss = evaluate(model, val_loader, args, device,
                                           is_multimodal=is_multimodal, image_token_id=image_token_id)
                        print(f"  [Eval]  Step {global_step:4d} | Val Loss: {val_loss:.4f}")

                epoch_loss = 0.0

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    print(f"  + Saved checkpoint to {ckpt_dir}")

        print(f"  Epoch {epoch + 1}/{args.num_epochs} complete.")

    # ---- Final Save ----
    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n+ Training complete. Model saved to {final_dir}")

    # ---- Final Evaluation ----
    if val_loader is not None:
        val_loss_after = evaluate(model, val_loader, args, device,
                                   is_multimodal=is_multimodal, image_token_id=image_token_id)
        print(f"\n[Eval] Final Val Loss (after training): {val_loss_after:.4f}")
        if val_loss_before is not None:
            delta = val_loss_before - val_loss_after
            print(f"[Eval] Val Loss improvement: {delta:+.4f} ({100*delta/val_loss_before:+.1f}%)")

    elapsed_min = (time.time() - start_time) / 60
    print(f"  Total time: {elapsed_min:.1f} min, "
          f"Avg loss: {total_loss / max(1, global_step):.4f}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> TrainingArgs:
    parser = argparse.ArgumentParser(
        description="Qwen3-VL-2B Mixture-of-Transformers Fine-Tuning"
    )

    parser.add_argument("--model_name", type=str, default="/home/tan0118/Qwen3-VL-2B-Instruct")
    parser.add_argument("--n_modalities", type=int, default=2)
    parser.add_argument("--modality_mask_strategy", type=str, default="alternate",
                        choices=["alternate", "first_half", "random"])
    parser.add_argument("--mot_attention", action="store_true", default=True)
    parser.add_argument("--mot_ffn", action="store_true", default=True)
    parser.add_argument("--no_mot_attention", action="store_false", dest="mot_attention")
    parser.add_argument("--no_mot_ffn", action="store_false", dest="mot_ffn")

    parser.add_argument("--precision", type=str, default="fp16",
                        choices=["fp16", "fp32", "bf16"])
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false",
                        dest="gradient_checkpointing")

    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--no_lora", action="store_false", dest="use_lora")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--output_dir", type=str, default="./mot_qwen3vl_output")
    parser.add_argument("--num_epochs", type=int, default=9)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=5)
    parser.add_argument("--eval_interval", type=int, default=0)

    parser.add_argument("--dataset", type=str, default="multimodal",
                        choices=["multimodal", "alpaca", "dummy"])
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--verbose", action="store_true", default=False,
                        help="Enable per-layer shape logging")
    parser.add_argument("--verbose_max_steps", type=int, default=1,
                        help="Max optimizer steps to log shapes for (default: 1)")

    raw_args = parser.parse_args()
    return TrainingArgs(
        model_name=raw_args.model_name,
        n_modalities=raw_args.n_modalities,
        modality_mask_strategy=raw_args.modality_mask_strategy,
        mot_attention=raw_args.mot_attention,
        mot_ffn=raw_args.mot_ffn,
        precision=raw_args.precision,
        gradient_checkpointing=raw_args.gradient_checkpointing,
        use_lora=raw_args.use_lora,
        lora_r=raw_args.lora_r,
        lora_alpha=raw_args.lora_alpha,
        lora_dropout=raw_args.lora_dropout,
        output_dir=raw_args.output_dir,
        num_epochs=raw_args.num_epochs,
        batch_size=raw_args.batch_size,
        gradient_accumulation_steps=raw_args.gradient_accumulation_steps,
        learning_rate=raw_args.learning_rate,
        weight_decay=raw_args.weight_decay,
        warmup_ratio=raw_args.warmup_ratio,
        max_length=raw_args.max_length,
        max_grad_norm=raw_args.max_grad_norm,
        log_interval=raw_args.log_interval,
        eval_interval=raw_args.eval_interval,
        dataset_name=raw_args.dataset,
        max_train_samples=raw_args.max_train_samples,
        val_ratio=raw_args.val_ratio,
        seed=raw_args.seed,
        save_steps=raw_args.save_steps,
        save_total_limit=raw_args.save_total_limit,
        verbose=raw_args.verbose,
        verbose_max_steps=raw_args.verbose_max_steps,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
