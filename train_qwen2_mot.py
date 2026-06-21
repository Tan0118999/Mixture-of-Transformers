#!/usr/bin/env python3
"""
Qwen2-1.5B Mixture-of-Transformers (MoT) Fine-Tuning
=====================================================

Adapts the MoT architecture (modality-aware sparsity in FFN + Attention)
onto Qwen2-0.5B for memory-efficient fine-tuning.

MoT Architecture Recap (from paper):
  - Each modality gets its own FFN expert (67% of non-embedding params)
  - Each modality gets its own Q/K/V/O attention projections
  - Global self-attention across all modalities
  - Modality-specific RMSNorm layers

Memory Budget (16GB VRAM, single GPU):
  ┌──────────────────────────────┬──────────┬──────────┐
  │ Mode                         │ VRAM     │ Feasible │
  ├──────────────────────────────┼──────────┼──────────┤
  │ LoRA + fp32                  │ ~10 GB   │ ✓        │
  │ LoRA + fp16                  │ ~7 GB    │ ✓        │
  │ LoRA + fp16 + grad_ckpt     │ ~6 GB    │ ✓        │
  │ Full ft + fp16 + grad_ckpt  │ ~14 GB   │ ✓ (tight)│
  │ Full ft + fp32               │ ~20 GB   │ ✗        │
  └──────────────────────────────┴──────────┴──────────┘

Default (safe): LoRA + fp16 + gradient checkpointing → ~6GB VRAM
Recommended: LoRA + fp32 if you need full-precision quality.

Quick Start:
  # Minimal (fits 6GB):
  python train_qwen2_mot.py

  # fp32 LoRA (fits 16GB, higher quality):
  python train_qwen2_mot.py --precision fp32 --lora_r 16 --lora_alpha 32

  # Full fine-tuning (tight fit, needs fp16 + grad ckpt):
  python train_qwen2_mot.py --no_lora --precision fp16 --gradient_checkpointing

Dependencies:
  pip install torch transformers datasets peft accelerate bitsandbytes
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
# MoT Utility: merge_modalities (reused from src/utils.py)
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

    # Infer full shape from the masks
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
# MoT FFN: modality-specific SwiGLU MLPs (wraps Qwen2MLP)
# ---------------------------------------------------------------------------

class MoTQwen2FFN(nn.Module):
    """Modality-untied FFN for Qwen2.

    Creates n_modalities independent copies of Qwen2MLP, replicating the
    pattern from ``src/simple_ModalityUntiedFeedForward.py`` but adapted
    to Qwen2's SwiGLU structure (gate_proj, up_proj, down_proj).
    """

    def __init__(self, base_mlp: nn.Module, n_modalities: int = 2, verbose: bool = False):
        super().__init__()
        self.n_modalities = n_modalities
        self.verbose = verbose

        # Deep-copy the base MLP for each modality (independent parameters)
        self.experts = nn.ModuleList([
            copy.deepcopy(base_mlp) for _ in range(n_modalities)
        ])

        # Modality-specific output normalization (RMSNorm)
        hidden_size = base_mlp.gate_proj.in_features
        base_dtype = next(base_mlp.gate_proj.parameters()).dtype
        base_device = next(base_mlp.gate_proj.parameters()).device
        self.expert_norms = nn.ModuleList([
            nn.RMSNorm(hidden_size, eps=1e-6).to(
                dtype=base_dtype, device=base_device
            )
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
        hidden_states: torch.Tensor,           # [bsz * seq_len, D]
        modality_masks: List[torch.Tensor],    # list of boolean masks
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
                                dtype=hidden_states.dtype,
                                device=hidden_states.device)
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
# MoT Attention: modality-specific Q/K/V/O projections + global attention
# ---------------------------------------------------------------------------

class MoTQwen2Attention(nn.Module):
    """Modality-untied Attention for Qwen2.

    Each modality has independent q_proj, k_proj, v_proj, o_proj.
    The attention computation (RoPE, GQA, scaled dot-product) is shared
    and operates globally over all tokens.

    Follows the pattern from ``src/simple_ModalityUntiedAttention.py``,
    adapted for Qwen2's GQA + RoPE attention mechanism.
    """

    def __init__(self, base_attn: nn.Module, layer_idx: int, n_modalities: int = 2, verbose: bool = False):
        super().__init__()
        self.n_modalities = n_modalities
        self.layer_idx = layer_idx
        self.verbose = verbose

        # --- Extract dimensions from the base attention module ---
        # Qwen2Attention stores dims in config & computed attributes
        cfg = base_attn.config
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.head_dim = base_attn.head_dim
        self.num_key_value_groups = base_attn.num_key_value_groups
        self.scaling = base_attn.scaling
        self.attention_dropout = base_attn.attention_dropout
        self.is_causal = base_attn.is_causal

        # --- Modality-specific projection layers ---
        # q_proj: [hidden_size → num_heads * head_dim]
        self.q_projs = nn.ModuleList([
            copy.deepcopy(base_attn.q_proj) for _ in range(n_modalities)
        ])
        # k_proj: [hidden_size → num_kv_heads * head_dim]
        self.k_projs = nn.ModuleList([
            copy.deepcopy(base_attn.k_proj) for _ in range(n_modalities)
        ])
        # v_proj: [hidden_size → num_kv_heads * head_dim]
        self.v_projs = nn.ModuleList([
            copy.deepcopy(base_attn.v_proj) for _ in range(n_modalities)
        ])
        # o_proj: [num_heads * head_dim → hidden_size]
        self.o_projs = nn.ModuleList([
            copy.deepcopy(base_attn.o_proj) for _ in range(n_modalities)
        ])

        # --- Modality-specific output norms ---
        # Match the dtype and device of the base attention weights
        base_dtype = next(base_attn.q_proj.parameters()).dtype
        base_device = next(base_attn.q_proj.parameters()).device
        self.expert_norms = nn.ModuleList([
            nn.RMSNorm(self.hidden_size, eps=1e-6).to(
                dtype=base_dtype, device=base_device
            )
            for _ in range(n_modalities)
        ])

        # --- Shared rotary embeddings ---
        # Re-use the base attention's rotary embedding if available,
        # otherwise create a new one from the config.
        if hasattr(base_attn, 'rotary_emb'):
            self.rotary_emb = base_attn.rotary_emb
        else:
            # Fallback: create Qwen2RotaryEmbedding from base attn's config
            # (Qwen2RotaryEmbedding needs head_dim, max_position_embeddings, base)
            from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
            try:
                config = base_attn.config if hasattr(base_attn, 'config') else None
            except Exception:
                config = None
            if config is not None:
                self.rotary_emb = Qwen2RotaryEmbedding(config=config)
            else:
                self.rotary_emb = Qwen2RotaryEmbedding(
                    dim=self.head_dim,
                    max_position_embeddings=32768,
                    base=1000000.0,
                )

        if self.verbose:
            self._log_weight_shapes()
            self._log_rotary_emb_info()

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
                print(f"[MoT-Attn]   modality[{i}] {name}.weight: {list(w.shape)}  "
                      f"(dtype={w.dtype})")
            if hasattr(self.expert_norms[i], 'weight'):
                print(f"[MoT-Attn]   modality[{i}] norm.weight: {list(self.expert_norms[i].weight.shape)}")

    def _log_rotary_emb_info(self):
        if hasattr(self, 'rotary_emb'):
            print(f"[MoT-Attn]   rotary_emb: present (head_dim={self.head_dim})")
        else:
            print("[MoT-Attn]   rotary_emb: not present")
        print(f"{'='*60}\n")

    def forward(
        self,
        hidden_states: torch.Tensor,          # [bsz, seq_len, D]
        position_ids: torch.Tensor,           # [bsz, seq_len]
        attention_mask: Optional[torch.Tensor],
        modality_masks: List[torch.Tensor],   # flat [bsz * seq_len] boolean masks
    ) -> Tuple[torch.Tensor, None]:
        bsz, q_len, _ = hidden_states.shape

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}] ══ Attention Forward (layer {self.layer_idx}) ══")
            print(f"[MoT-Attn{self.layer_idx}]   input: {list(hidden_states.shape)}  "
                  f"(bsz={bsz}, seq_len={q_len}, dtype={hidden_states.dtype})")

        # Reshape masks from flat [bsz * seq_len] to 2D [bsz, seq_len]
        modality_masks_2d = [m.view(bsz, q_len) for m in modality_masks]

        # --- 1. Modality-specific Q/K/V projections ---
        q_list, k_list, v_list = [], [], []
        for i in range(self.n_modalities):
            mask_2d = modality_masks_2d[i]
            n_tokens = mask_2d.sum().item()
            if self.verbose:
                print(f"[MoT-Attn{self.layer_idx}]   modality[{i}] mask: n_tokens={n_tokens}/{bsz * q_len}")

            if n_tokens == 0:
                q_list.append(torch.empty(0, self.num_heads * self.head_dim,
                                          dtype=hidden_states.dtype,
                                          device=hidden_states.device))
                k_list.append(torch.empty(0, self.num_key_value_heads * self.head_dim,
                                          dtype=hidden_states.dtype,
                                          device=hidden_states.device))
                v_list.append(torch.empty(0, self.num_key_value_heads * self.head_dim,
                                          dtype=hidden_states.dtype,
                                          device=hidden_states.device))
                continue

            h_modality = hidden_states[mask_2d]
            q_i = self.q_projs[i](h_modality)
            k_i = self.k_projs[i](h_modality)
            v_i = self.v_projs[i](h_modality)
            q_list.append(q_i)
            k_list.append(k_i)
            v_list.append(v_i)

            if self.verbose:
                print(f"[MoT-Attn{self.layer_idx}]     q_proj[{i}] → Q: {list(q_i.shape)}")
                print(f"[MoT-Attn{self.layer_idx}]     k_proj[{i}] → K: {list(k_i.shape)}")
                print(f"[MoT-Attn{self.layer_idx}]     v_proj[{i}] → V: {list(v_i.shape)}")

        # --- 2. Merge back into full sequence order ---
        query_states = merge_modalities(q_list, modality_masks)   # [bsz*q_len, D]
        key_states   = merge_modalities(k_list, modality_masks)
        value_states = merge_modalities(v_list, modality_masks)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   after merge Q: {list(query_states.shape)}")
            print(f"[MoT-Attn{self.layer_idx}]   after merge K: {list(key_states.shape)}")
            print(f"[MoT-Attn{self.layer_idx}]   after merge V: {list(value_states.shape)}")

        # --- 3. Reshape for multi-head attention ---
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states   = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   after reshape + transpose:")
            print(f"[MoT-Attn{self.layer_idx}]     Q: {list(query_states.shape)}  (num_heads={self.num_heads})")
            print(f"[MoT-Attn{self.layer_idx}]     K: {list(key_states.shape)}  (num_kv_heads={self.num_key_value_heads})")
            print(f"[MoT-Attn{self.layer_idx}]     V: {list(value_states.shape)}")

        # --- 4. Apply Rotary Position Embeddings (RoPE) ---
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = self._apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # --- 5. GQA: repeat key-value heads for grouped query attention ---
        key_states = self._repeat_kv(key_states, self.num_key_value_groups)
        value_states = self._repeat_kv(value_states, self.num_key_value_groups)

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
        attn_output_flat = attn_output.view(bsz * q_len, -1)  # [bsz*q_len, D]

        if self.verbose:
            print(f"[MoT-Attn{self.layer_idx}]   after reshape back (flat): {list(attn_output_flat.shape)}")

        # --- 8. Modality-specific output projection + normalization ---
        o_list: List[torch.Tensor] = []
        for i in range(self.n_modalities):
            mask = modality_masks[i]
            n_tokens = mask.sum().item()
            if n_tokens == 0:
                o_list.append(torch.empty(0, self.hidden_size,
                                          dtype=attn_output_flat.dtype,
                                          device=attn_output_flat.device))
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

    # ---- Static helpers (re-implemented for standalone use) ----

    @staticmethod
    def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        """Apply rotary position embeddings (from Qwen2 internals)."""
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (MoTQwen2Attention._rotate_half(q) * sin)
        k_embed = (k * cos) + (MoTQwen2Attention._rotate_half(k) * sin)
        return q_embed, k_embed

    @staticmethod
    def _rotate_half(x):
        """Rotate half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Repeat key/value states for grouped-query attention."""
        if n_rep == 1:
            return hidden_states
        batch, num_kv_heads, slen, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_kv_heads, n_rep, slen, head_dim
        )
        return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


# ---------------------------------------------------------------------------
# MoT Decoder Layer: replaces Qwen2DecoderLayer.self_attn and .mlp
# ---------------------------------------------------------------------------

class MoTQwen2DecoderLayer(nn.Module):
    """Qwen2 decoder layer with MoT-ized attention and FFN.

    Wraps a standard Qwen2DecoderLayer, replacing self_attn and mlp with
    modality-untied versions while preserving input_layernorm and
    post_attention_layernorm from the original layer.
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

        # Preserve original layer norms
        self.input_layernorm = base_layer.input_layernorm
        self.post_attention_layernorm = base_layer.post_attention_layernorm

        # Replace attention with MoT version
        if mot_attention and hasattr(base_layer, 'self_attn'):
            self.self_attn = MoTQwen2Attention(
                base_layer.self_attn, layer_idx, n_modalities, verbose=verbose
            )
        else:
            self.self_attn = base_layer.self_attn

        # Replace MLP/FFN with MoT version
        if mot_ffn and hasattr(base_layer, 'mlp'):
            self.mlp = MoTQwen2FFN(base_layer.mlp, n_modalities, verbose=verbose)
        else:
            self.mlp = base_layer.mlp

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        modality_masks: List[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}] ┌─ Decoder Layer {self.layer_idx} ─┐")
            print(f"[MoT-Layer{self.layer_idx}]   input: {list(hidden_states.shape)}")

        # Pre-attention RMSNorm
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after input_layernorm: {list(hidden_states.shape)}  "
                  f"(norm type: {type(self.input_layernorm).__name__})")

        # MoT Attention
        if isinstance(self.self_attn, MoTQwen2Attention):
            attn_out, _ = self.self_attn(
                hidden_states, position_ids, attention_mask, modality_masks
            )
        else:
            # Standard Qwen2Attention - ignore modality_masks
            attn_out, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=(None, None),   # Qwen2 uses internal RoPE
                attention_mask=attention_mask,
                **kwargs,
            )
        hidden_states = residual + attn_out

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after attention + residual: {list(hidden_states.shape)}")

        # Post-attention RMSNorm
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        if self.verbose:
            print(f"[MoT-Layer{self.layer_idx}]   after post_attention_layernorm: {list(hidden_states.shape)}  "
                  f"(norm type: {type(self.post_attention_layernorm).__name__})")

        # MoT FFN
        if isinstance(self.mlp, MoTQwen2FFN):
            # Flatten for FFN processing (FFN operates on [bsz*seq, D])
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
# Model Conversion: Qwen2ForCausalLM → MoT-Qwen2
# ---------------------------------------------------------------------------

def convert_qwen2_to_mot(
    model: nn.Module,
    n_modalities: int = 2,
    mot_attention: bool = True,
    mot_ffn: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """Replace every Qwen2DecoderLayer with an MoTQwen2DecoderLayer.

    Args:
        model: Qwen2ForCausalLM (or Qwen2Model) from HuggingFace transformers.
        n_modalities: Number of modality experts (default 2).
        mot_attention: Enable MoT for attention projections.
        mot_ffn: Enable MoT for FFN.
        verbose: Print conversion progress AND enable per-layer shape logging
                 (FFN/Attention/LayerNorm shapes during forward).

    Returns:
        Model with MoT-ized layers (in-place modification).
    """
    # Navigate to the transformer layers
    base_model = model if hasattr(model, 'model') else model
    if hasattr(base_model, 'model'):
        base_model = base_model.model  # Qwen2ForCausalLM → Qwen2Model

    layers = base_model.layers
    num_layers = len(layers)

    if verbose:
        attn_flag = "✓" if mot_attention else "✗"
        ffn_flag = "✓" if mot_ffn else "✗"
        print(f"\n[MoT Conversion] n_modalities={n_modalities}, "
              f"attention={attn_flag}, ffn={ffn_flag}")
        print(f"[MoT Conversion] Converting {num_layers} decoder layers...")

    for idx, layer in enumerate(layers):
        layers[idx] = MoTQwen2DecoderLayer(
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
    input_ids: torch.Tensor,        # [bsz, seq_len]
    n_modalities: int = 2,
    strategy: str = "alternate",    # "alternate" | "first_half" | "random"
) -> List[torch.Tensor]:
    """Generate modality routing masks for a batch of token sequences.

    Args:
        input_ids: Token IDs [bsz, seq_len].
        n_modalities: Number of modalities.
        strategy: How to assign tokens to modalities.
            - "alternate": Token positions alternate between modalities.
              Position 0 → modality 0, position 1 → modality 1, etc.
            - "first_half": First half of tokens → modality 0, rest → modality 1.
            - "random": Random assignment (seeded).

    Returns:
        List of n_modalities boolean masks, each of shape [bsz * seq_len].
    """
    bsz, seq_len = input_ids.shape

    # Generate a 2D modality assignment map [bsz, seq_len]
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

    # Flatten and create boolean masks
    assignment_flat = assignment.flatten()  # [bsz * seq_len]
    masks = [
        (assignment_flat == m) for m in range(n_modalities)
    ]
    return masks


# ---------------------------------------------------------------------------
# Data Loading — unified multi-dataset loader with train/val split
# ---------------------------------------------------------------------------

# Prompt templates for each dataset family
_PROMPT_TEMPLATES = {
    "alpaca": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:\n{output}"
    ),
    "alpaca_with_input": (
        "Below is an instruction that describes a task, paired with an input "
        "that provides further context. Write a response that appropriately "
        "completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
    ),
    "dolly": (
        "### Instruction:\n{instruction}\n{context}"
        "### Response:\n{response}"
    ),
    "simple": (
        "{instruction}\n\n{output}"
    ),
}


def _format_example_dolly(row: dict) -> str:
    """Format a Dolly-15k example into a prompt-completion string."""
    ctx = f"### Context:\n{row['context']}\n\n" if row.get("context", "").strip() else ""
    return (
        f"### Instruction:\n{row['instruction']}\n\n"
        f"{ctx}"
        f"### Response:\n{row['response']}"
    )


def _format_example_common(row: dict, template_key: str = "alpaca") -> str:
    """Format an instruction example using a named prompt template.

    Supports alpaca-style (instruction/input/output) and
    no_robots-style (messages with user/assistant roles).
    """
    # no_robots uses a messages list
    if "messages" in row:
        parts = []
        for msg in row["messages"]:
            if msg["role"] == "user":
                parts.append(f"### Instruction:\n{msg['content']}")
            elif msg["role"] == "assistant":
                parts.append(f"### Response:\n{msg['content']}")
        return "\n\n".join(parts)

    # Standard instruction/input/output schema
    inst = row.get("instruction", row.get("prompt", ""))
    inp = row.get("input", "")
    out = row.get("output", row.get("response", row.get("completion", "")))

    if inp and inp.strip():
        tmpl = _PROMPT_TEMPLATES.get(
            f"{template_key}_with_input",
            _PROMPT_TEMPLATES["alpaca_with_input"],
        )
        return tmpl.format(instruction=inst, input=inp, output=out)
    else:
        tmpl = _PROMPT_TEMPLATES.get(template_key, _PROMPT_TEMPLATES["simple"])
        return tmpl.format(instruction=inst, output=out)


def _tokenize_batch(
    texts: list,
    tokenizer,
    max_length: int,
) -> dict:
    """Tokenize a list of text strings and produce labels."""
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )
    tokenized["labels"] = tokenized["input_ids"].clone()
    tokenized["labels"][tokenized["attention_mask"] == 0] = -100
    return tokenized


def _to_torch_dataset(tokenized: dict, num_samples: int | None = None) -> torch.utils.data.Dataset:
    """Wrap a tokenized dict into a map-style torch Dataset."""
    class _MapDataset(torch.utils.data.Dataset):
        def __init__(self, data, n):
            self.data = data
            self._len = min(n, len(data["input_ids"])) if n else len(data["input_ids"])

        def __len__(self):
            return self._len

        def __getitem__(self, idx):
            return {
                "input_ids": self.data["input_ids"][idx],
                "attention_mask": self.data["attention_mask"][idx],
                "labels": self.data["labels"][idx],
            }

    return _MapDataset(tokenized, num_samples)


def load_dataset_with_splits(
    tokenizer,
    dataset_name: str = "dolly",
    max_length: int = 512,
    max_samples: int = 2000,
    val_ratio: float = 0.1,
) -> tuple:
    """Load a real instruction dataset with train/validation split.

    Supported datasets:
      - ``dolly``: ``databricks/databricks-dolly-15k`` (15k human, diverse)
      - ``no_robots``: ``HuggingFaceH4/no_robots`` (10k curated, has native test)
      - ``alpaca``: ``tatsu-lab/alpaca`` (52k GPT-3.5 generated)

    Returns:
        (train_dataset, val_dataset, train_size, val_size)
        If val_ratio=0, val_dataset is None.
    """
    if dataset_name == "dummy":
        ds = _dummy_dataset(tokenizer, max_length, num_samples=max_samples)
        if val_ratio > 0 and len(ds) > 10:
            n_val = max(1, int(len(ds) * val_ratio))
            n_train = len(ds) - n_val
            indices = torch.randperm(len(ds)).tolist()
            train_ds = torch.utils.data.Subset(ds, indices[:n_train])
            val_ds = torch.utils.data.Subset(ds, indices[n_train:n_train + n_val])
            return train_ds, val_ds, n_train, n_val
        return ds, None, len(ds), 0

    try:
        from datasets import load_dataset
    except ImportError:
        print("[WARNING] `datasets` not installed. Using dummy data.")
        ds = _dummy_dataset(tokenizer, max_length, num_samples=max_samples)
        return ds, None, len(ds), 0

    # ---- Load raw dataset ----
    dataset_config = {
        "dolly": {
            "path": "databricks/databricks-dolly-15k",
            "split": "train",
            "format_fn": _format_example_dolly,
            "desc": "Dolly-15k (human-annotated)",
        },
        "no_robots": {
            "path": "HuggingFaceH4/no_robots",
            "split": "train",  # also has "test" split with 500 samples
            "format_fn": _format_example_common,
            "desc": "No Robots (10k curated instructions)",
        },
        "alpaca": {
            "path": "tatsu-lab/alpaca",
            "split": "train",
            "format_fn": _format_example_common,
            "desc": "Alpaca (52k GPT-3.5)",
        },
    }

    cfg = dataset_config.get(dataset_name)
    if cfg is None:
        print(f"[WARNING] Unknown dataset '{dataset_name}'. Using dummy data.")
        ds = _dummy_dataset(tokenizer, max_length, num_samples=max_samples)
        return ds, None, len(ds), 0

    print(f"  Downloading {cfg['desc']}...")

    try:
        raw = load_dataset(cfg["path"], split=cfg["split"])
    except Exception as e:
        print(f"[WARNING] Could not load dataset: {e}. Using dummy data.")
        ds = _dummy_dataset(tokenizer, max_length, num_samples=max_samples)
        return ds, None, len(ds), 0

    # ---- For no_robots: also load the native test split ----
    val_raw = None
    if dataset_name == "no_robots":
        try:
            val_raw = load_dataset(cfg["path"], split="test")
        except Exception:
            pass  # If test split unavailable, fall through to manual split

    # ---- Truncate to max_samples ----
    raw = raw.select(range(min(max_samples, len(raw))))
    if val_raw is not None:
        val_raw = val_raw.select(range(min(int(max_samples * val_ratio), len(val_raw))))

    # ---- Format & tokenize ----
    format_fn = cfg["format_fn"]

    def _format_map(examples):
        texts = [format_fn(examples) for examples in _iter_examples(examples, dataset_name)]
        return _tokenize_batch(texts, tokenizer, max_length)

    print(f"  Tokenizing (max_length={max_length})...")
    tokenized = raw.map(
        _format_map,
        batched=True,
        batch_size=200,
        remove_columns=raw.column_names,
        desc="Tokenizing train",
    )

    if val_raw is not None:
        val_tokenized = val_raw.map(
            _format_map,
            batched=True,
            batch_size=200,
            remove_columns=val_raw.column_names,
            desc="Tokenizing val",
        )
        train_ds = _to_torch_dataset(tokenized)
        val_ds = _to_torch_dataset(val_tokenized)
        train_size, val_size = len(train_ds), len(val_ds)
    elif val_ratio > 0 and len(tokenized) > 10:
        # Manual train/val split
        split = tokenized.train_test_split(test_size=val_ratio, seed=42)
        train_ds = _to_torch_dataset(split["train"])
        val_ds = _to_torch_dataset(split["test"])
        train_size, val_size = len(train_ds), len(val_ds)
    else:
        train_ds = _to_torch_dataset(tokenized)
        val_ds = None
        train_size, val_size = len(train_ds), 0

    print(f"  Train: {train_size} samples, Val: {val_size} samples")
    return train_ds, val_ds, train_size, val_size


def _iter_examples(batch: dict, dataset_name: str):
    """Yield individual example dicts from a batch dict."""
    keys = list(batch.keys())
    n = len(batch[keys[0]])
    for i in range(n):
        yield {k: batch[k][i] for k in keys}


# Keep _dummy_dataset for offline / test usage
def _dummy_dataset(tokenizer, max_length: int = 128, num_samples: int = 500):
    """Create a tiny dummy dataset for offline testing."""
    texts = [
        "The capital of France is Paris. It is known for the Eiffel Tower.",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a popular programming language for data science.",
        "The Mixture-of-Transformers architecture enables multi-modal generation.",
        "Fine-tuning large language models requires careful memory management.",
    ] * (num_samples // 5 + 1)

    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self):
            tokenized = tokenizer(
                texts[:num_samples],
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            self.data = {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"],
                "labels": tokenized["input_ids"].clone(),
            }
            self.data["labels"][self.data["attention_mask"] == 0] = -100

        def __len__(self):
            return len(self.data["input_ids"])

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self.data.items()}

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
        model: MoT-converted Qwen2 model.
        r: LoRA rank.
        alpha: LoRA scaling factor.
        dropout: LoRA dropout.
        target_modules: List of module attribute names to target.
                        Default: expert-related projections.
    """
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        raise ImportError(
            "LoRA requires `peft`. Install: pip install peft"
        )

    # Freeze all parameters first, then let LoRA add trainable adapters
    for param in model.parameters():
        param.requires_grad = False

    if target_modules is None:
        # PEFT uses re.fullmatch when target_modules is a STRING,
        # but simple suffix-matching when it's a list.
        # So we join all patterns into a single regex string.
        # Matches: model.layers.N.self_attn.{q,k,v,o}_projs.N  (attention experts)
        #       or model.layers.N.mlp.experts.N.{gate,up,down}_proj (FFN experts)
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
    model_name: str = "Qwen/Qwen2-0.5B"
    n_modalities: int = 2
    modality_mask_strategy: str = "alternate"  # alternate | first_half | random
    mot_attention: bool = True
    mot_ffn: bool = True

    # Precision & Memory
    precision: str = "fp16"           # fp16 | fp32 | bf16
    gradient_checkpointing: bool = True

    # LoRA
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05

    # Training hyperparams
    output_dir: str = "./mot_qwen2_output"
    num_epochs: int = 1
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_length: int = 512
    max_grad_norm: float = 1.0
    log_interval: int = 10

    # Data
    dataset_name: str = "dolly"        # dolly | no_robots | alpaca | dummy
    max_train_samples: int = 2000
    val_split_ratio: float = 0.1       # fraction held out for validation
    val_log_interval: int = 50         # steps between validation runs

    # Misc
    seed: int = 42
    save_steps: int = 500
    save_total_limit: int = 2
    verbose: bool = False
    verbose_max_steps: int = 1


# ---------------------------------------------------------------------------
# Main Training Script
# ---------------------------------------------------------------------------

def _disable_mot_verbose(model: nn.Module):
    """Disable verbose logging on all MoT decoder layers.

    Traverses model → transformer → layers and sets verbose=False
    on every MoTQwen2DecoderLayer (and its children).
    """
    transformer = model
    while hasattr(transformer, 'model') and not hasattr(transformer, 'layers'):
        transformer = transformer.model
    if not hasattr(transformer, 'layers'):
        return
    for layer in transformer.layers:
        if isinstance(layer, MoTQwen2DecoderLayer):
            layer.verbose = False
            if isinstance(layer.self_attn, MoTQwen2Attention):
                layer.self_attn.verbose = False
            if isinstance(layer.mlp, MoTQwen2FFN):
                layer.mlp.verbose = False


def main(args: TrainingArgs):
    # ---- Setup ----
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type != "cuda":
        raise RuntimeError("This script requires a CUDA-capable GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {gpu_name}, {vram_gb:.1f} GB VRAM")
    print(f"[Config] precision={args.precision}, lora={args.use_lora}, "
          f"grad_ckpt={args.gradient_checkpointing}, "
          f"n_modalities={args.n_modalities}")

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    compute_dtype = dtype_map.get(args.precision, torch.float16)

    # ---- Load Tokenizer & Model ----
    print(f"\n[Step 1/5] Loading {args.model_name}...")
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
        device_map="auto" if not args.use_lora else None,
    )

    # Enable gradient checkpointing early (saves memory during conversion)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[GradCkpt] Gradient checkpointing enabled")

    # ---- Convert to MoT ----
    print("\n[Step 2/5] Converting to Mixture-of-Transformers...")
    model = convert_qwen2_to_mot(
        model,
        n_modalities=args.n_modalities,
        mot_attention=args.mot_attention,
        mot_ffn=args.mot_ffn,
        verbose=args.verbose,
    )

    # Re-enable gradient checkpointing after MoT layer replacement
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
        # Make all parameters trainable
        for param in model.parameters():
            param.requires_grad = True

    # Move model to device (always needed since we set device_map=None for LoRA)
    model = model.to(device)

    model.train()

    # ---- Load Data ----
    print("\n[Step 4/5] Loading dataset...")
    train_ds, val_ds, train_size, val_size = load_dataset_with_splits(
        tokenizer,
        dataset_name=args.dataset_name,
        max_length=args.max_length,
        max_samples=args.max_train_samples,
        val_ratio=args.val_split_ratio,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
        )
    print(f"  Train: {train_size} samples → {len(train_loader)} batches/epoch "
          f"(BS={args.batch_size} × GA={args.gradient_accumulation_steps} = "
          f"effective BS={args.batch_size * args.gradient_accumulation_steps})")
    if val_loader:
        print(f"  Val:   {val_size} samples → {len(val_loader)} batches")

    # ---- Optimizer & Scheduler ----
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- AMP Scaler (for fp16 only) ----
    scaler = None
    if args.precision == "fp16":
        scaler = torch.amp.GradScaler("cuda")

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

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # ---- Generate modality masks ----
            modality_masks = create_modality_masks(
                input_ids,
                n_modalities=args.n_modalities,
                strategy=args.modality_mask_strategy,
            )

            # ---- Forward pass (with mixed precision) ----
            with torch.amp.autocast(
                "cuda", dtype=compute_dtype, enabled=(args.precision != "fp32")
            ):
                # MoT model forward: we need to pass modality_masks to each layer.
                # We do this via a custom forward that intercepts the decoder layers.
                outputs = _mot_model_forward(
                    model, input_ids, attention_mask, modality_masks, labels
                )
                loss = outputs["loss"] / args.gradient_accumulation_steps

            # ---- Backward ----
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            epoch_loss += loss.item() * args.gradient_accumulation_steps

            # ---- Gradient accumulation step ----
            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                total_loss += epoch_loss

                # ---- Disable verbose logging after N steps ----
                if args.verbose and global_step == args.verbose_max_steps:
                    _disable_mot_verbose(model)
                    print(f"[Verbose] Shape logging disabled after {global_step} step(s).")

                # ---- Logging ----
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

                epoch_loss = 0.0

                # ---- Save checkpoint ----
                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    print(f"  ✓ Saved checkpoint to {ckpt_dir}")

        print(f"  Epoch {epoch + 1}/{args.num_epochs} complete.")

        # ---- Validation (after each epoch) ----
        if val_loader is not None:
            val_loss = _run_validation(
                model, val_loader, args, compute_dtype, device
            )
            print(f"  Val Loss: {val_loss:.4f}")
        else:
            val_loss = None

    # ---- Final Save ----
    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n✓ Training complete. Model saved to {final_dir}")

    elapsed_min = (time.time() - start_time) / 60
    print(f"  Total time: {elapsed_min:.1f} min, "
          f"Avg loss: {total_loss / max(1, global_step):.4f}")


# ---------------------------------------------------------------------------
# Validation Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_validation(
    model: nn.Module,
    val_loader: DataLoader,
    args,
    compute_dtype: torch.dtype,
    device: torch.device,
) -> float:
    """Compute average loss over the validation set."""
    model.eval()
    total_val_loss = 0.0
    val_batches = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        modality_masks = create_modality_masks(
            input_ids,
            n_modalities=args.n_modalities,
            strategy=args.modality_mask_strategy,
        )

        with torch.amp.autocast(
            "cuda", dtype=compute_dtype,
            enabled=(args.precision != "fp32"),
        ):
            outputs = _mot_model_forward(
                model, input_ids, attention_mask, modality_masks, labels
            )
        total_val_loss += outputs["loss"].item()
        val_batches += 1

    model.train()
    return total_val_loss / max(1, val_batches)


# ---------------------------------------------------------------------------
# Custom MoT Forward Pass
# ---------------------------------------------------------------------------

def _mot_model_forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    modality_masks: List[torch.Tensor],
    labels: Optional[torch.Tensor] = None,
):
    """Forward pass through the MoT-converted Qwen2 model.

    Intercepts the decoder layers to inject modality_masks into each
    MoTQwen2DecoderLayer. The standard Qwen2Model.forward doesn't know
    about modality_masks, so we call the sub-modules manually.
    """
    # Navigate to the transformer model (unwraps PeftModel → CausalLM → BaseModel)
    # After LoRA: model is PeftModel → model.model is Qwen2ForCausalLM → .model is Qwen2Model
    # Without LoRA: model is Qwen2ForCausalLM → .model is Qwen2Model
    transformer = model
    while hasattr(transformer, 'model') and not hasattr(transformer, 'layers'):
        transformer = transformer.model

    # 1. Embed tokens
    if hasattr(transformer, 'embed_tokens'):
        hidden_states = transformer.embed_tokens(input_ids)
    else:
        hidden_states = transformer.get_input_embeddings()(input_ids)

    # 2. Position IDs
    bsz, seq_len = input_ids.shape
    position_ids = torch.arange(
        seq_len, dtype=torch.long, device=input_ids.device
    ).unsqueeze(0).expand(bsz, -1)

    # 3. Build 4D causal attention mask
    causal_mask_4d = _make_causal_mask(attention_mask, hidden_states.dtype, seq_len)

    # 4. Pass through MoT decoder layers (with modality_masks)
    for layer in transformer.layers:
        if isinstance(layer, MoTQwen2DecoderLayer):
            hidden_states = layer(
                hidden_states,
                position_ids=position_ids,
                attention_mask=causal_mask_4d,
                modality_masks=modality_masks,
            )
        else:
            # Fallback for non-MoT layers
            layer_output = layer(
                hidden_states,
                position_embeddings=(None, None),
                attention_mask=causal_mask_4d,
            )
            hidden_states = layer_output[0] if isinstance(layer_output, tuple) else layer_output

    # 5. Final layer norm
    if hasattr(transformer, 'norm'):
        hidden_states = transformer.norm(hidden_states)

    # 6. LM head
    if hasattr(model, 'lm_head'):
        lm_head = model.lm_head
    else:
        lm_head = transformer.get_output_embeddings()

    logits = lm_head(hidden_states)

    # 7. Compute loss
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
    """Create a 4D causal attention mask from a 2D padding mask.

    dtype_hint is used to compute a safe float min for masking.
    If dtype_hint is integral (e.g. long), fp32 is used as fallback.
    """
    bsz = attention_mask.shape[0]
    device = attention_mask.device

    # If dtype_hint is integral (e.g. long), fall back to fp32
    if not dtype_hint.is_floating_point:
        mask_dtype = torch.float32
    else:
        mask_dtype = dtype_hint

    finfo_min = torch.finfo(mask_dtype).min

    # Convert padding mask: 1 → keep, 0 → mask out
    # Must do arithmetic in the target dtype to avoid fp64 promotion
    padding_mask = attention_mask[:, None, None, :].to(mask_dtype)
    one = torch.tensor(1.0, dtype=mask_dtype, device=device)
    min_val = torch.tensor(finfo_min, dtype=mask_dtype, device=device)
    padding_mask = (one - padding_mask) * min_val

    # Causal mask (lower triangular)
    causal_mask = torch.full(
        (seq_len, seq_len), min_val.item(), device=device, dtype=mask_dtype
    )
    causal_mask = torch.triu(causal_mask, diagonal=1)
    causal_mask = causal_mask[None, None, :, :].expand(bsz, 1, -1, -1)

    # Combine: causal AND padding
    combined_mask = causal_mask + padding_mask
    return combined_mask


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> TrainingArgs:
    parser = argparse.ArgumentParser(
        description="Qwen2-1.5B Mixture-of-Transformers Fine-Tuning (16GB VRAM)"
    )

    # Model
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-0.5B")
    parser.add_argument("--n_modalities", type=int, default=2)
    parser.add_argument("--modality_mask_strategy", type=str, default="alternate",
                        choices=["alternate", "first_half", "random"])
    parser.add_argument("--mot_attention", action="store_true", default=True)
    parser.add_argument("--mot_ffn", action="store_true", default=True)
    parser.add_argument("--no_mot_attention", action="store_false", dest="mot_attention")
    parser.add_argument("--no_mot_ffn", action="store_false", dest="mot_ffn")

    # Precision & Memory
    parser.add_argument("--precision", type=str, default="fp16",
                        choices=["fp16", "fp32", "bf16"])
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false",
                        dest="gradient_checkpointing")

    # LoRA
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--no_lora", action="store_false", dest="use_lora")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training
    parser.add_argument("--output_dir", type=str, default="./mot_qwen2_output")
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)

    # Data
    parser.add_argument("--dataset", type=str, default="dolly",
                        choices=["dolly", "no_robots", "alpaca", "dummy"],
                        help="Training dataset (dolly: 15k human, no_robots: 10k curated, alpaca: 52k)")
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--val_split_ratio", type=float, default=0.1,
                        help="Fraction of data held out for validation (0=no val)")
    parser.add_argument("--val_log_interval", type=int, default=50,
                        help="Steps between validation runs")

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--verbose", action="store_true", default=False,
                        help="Enable per-layer shape logging (FFN, Attention, LayerNorm)")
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
        dataset_name=raw_args.dataset,
        max_train_samples=raw_args.max_train_samples,
        val_split_ratio=raw_args.val_split_ratio,
        val_log_interval=raw_args.val_log_interval,
        seed=raw_args.seed,
        save_steps=raw_args.save_steps,
        save_total_limit=raw_args.save_total_limit,
        verbose=raw_args.verbose,
        verbose_max_steps=raw_args.verbose_max_steps,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
