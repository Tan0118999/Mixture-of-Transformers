#!/usr/bin/env python3
"""
Vividha-4 Multi-Modal Training: MoT / MoE / Dense
===================================================

Unified script for Mixture-of-Transformers (MoT), Mixture-of-Experts (MoE),
and Dense Transformer training on Vividha-4 (4 modalities: text, image, audio, 3D).

Usage:
  python train_vividha.py --method mot  --max_samples 2000 --num_epochs 3
  python train_vividha.py --method moe  --max_samples 2000 --num_epochs 3
  python train_vividha.py --method dense --max_samples 2000 --num_epochs 3
"""

import argparse, copy, gc, math, os, sys, time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from vividha_loader import (
    load_vividha_samples, load_vividha_val_samples,
    VividhaMultiModalDataset, vividha_collate, create_modality_masks_4way,
)

# ──────────────────────────────── MoT Classes ────────────────────────────────

def _rotate_half(x):
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)

def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

def _repeat_kv(hidden_states, n_rep):
    if n_rep == 1: return hidden_states
    b, nkv, s, hd = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, nkv, n_rep, s, hd).reshape(b, nkv * n_rep, s, hd)

def _merge_modalities(expert_outputs, modality_masks):
    if len(expert_outputs) == 1:
        return expert_outputs[0]
    total_tokens = modality_masks[0].shape[0]
    dtype = expert_outputs[0].dtype; device = expert_outputs[0].device
    # Use zeros + scatter — autograd tracks via assigned expert outputs
    merged = torch.zeros(total_tokens, expert_outputs[0].shape[-1], dtype=dtype, device=device)
    for i in range(len(expert_outputs)):
        idx = modality_masks[i].nonzero(as_tuple=True)[0]
        if len(idx) > 0:
            merged[idx] = expert_outputs[i].to(dtype=dtype)
    return merged

class MoTFFN(nn.Module):
    def __init__(self, base_mlp, n_modalities):
        super().__init__()
        self.n_modalities = n_modalities
        self.experts = nn.ModuleList([copy.deepcopy(base_mlp) for _ in range(n_modalities)])
        h = base_mlp.hidden_size
        dt = next(base_mlp.gate_proj.parameters()).dtype
        dv = next(base_mlp.gate_proj.parameters()).device
        self.expert_norms = nn.ModuleList([nn.RMSNorm(h, eps=1e-6).to(dtype=dt, device=dv) for _ in range(n_modalities)])

    def forward(self, hidden_states, modality_masks):
        expert_outputs = []
        for i in range(self.n_modalities):
            mask = modality_masks[i]
            if mask.sum() == 0:
                expert_outputs.append(torch.zeros(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device))
                continue
            x_i = hidden_states[mask]; x_i = self.experts[i](x_i); x_i = self.expert_norms[i](x_i)
            expert_outputs.append(x_i)
        return _merge_modalities(expert_outputs, modality_masks)

class MoTAttention(nn.Module):
    def __init__(self, base_attn, layer_idx, n_modalities):
        super().__init__()
        self.n_modalities = n_modalities; self.layer_idx = layer_idx
        cfg = base_attn.config
        self.hidden_size = cfg.hidden_size; self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads; self.head_dim = base_attn.head_dim
        self.num_key_value_groups = base_attn.num_key_value_groups
        self.scaling = base_attn.scaling; self.attention_dropout = base_attn.attention_dropout
        self.is_causal = base_attn.is_causal
        self.q_projs = nn.ModuleList([copy.deepcopy(base_attn.q_proj) for _ in range(n_modalities)])
        self.k_projs = nn.ModuleList([copy.deepcopy(base_attn.k_proj) for _ in range(n_modalities)])
        self.v_projs = nn.ModuleList([copy.deepcopy(base_attn.v_proj) for _ in range(n_modalities)])
        self.o_projs = nn.ModuleList([copy.deepcopy(base_attn.o_proj) for _ in range(n_modalities)])
        self.q_norms = nn.ModuleList([copy.deepcopy(base_attn.q_norm) for _ in range(n_modalities)])
        self.k_norms = nn.ModuleList([copy.deepcopy(base_attn.k_norm) for _ in range(n_modalities)])
        dt = next(base_attn.q_proj.parameters()).dtype; dv = next(base_attn.q_proj.parameters()).device
        self.expert_norms = nn.ModuleList([nn.RMSNorm(self.hidden_size, eps=1e-6).to(dtype=dt, device=dv) for _ in range(n_modalities)])

    def forward(self, hidden_states, position_embeddings, attention_mask, modality_masks):
        bsz, q_len, _ = hidden_states.shape
        mm2d = [m.view(bsz, q_len) for m in modality_masks]; cos, sin = position_embeddings
        ql, kl, vl = [], [], []
        for i in range(self.n_modalities):
            m = mm2d[i]; nt = m.sum().item()
            if nt == 0:
                ql.append(torch.empty(0, self.num_heads*self.head_dim, dtype=hidden_states.dtype, device=hidden_states.device))
                kl.append(torch.empty(0, self.num_key_value_heads*self.head_dim, dtype=hidden_states.dtype, device=hidden_states.device))
                vl.append(torch.empty(0, self.num_key_value_heads*self.head_dim, dtype=hidden_states.dtype, device=hidden_states.device))
                continue
            h = hidden_states[m]; n = h.shape[0]
            qi = self.q_projs[i](h).view(n, self.num_heads, self.head_dim); qi = self.q_norms[i](qi).view(n, -1)
            ki = self.k_projs[i](h).view(n, self.num_key_value_heads, self.head_dim); ki = self.k_norms[i](ki).view(n, -1)
            vi = self.v_projs[i](h)
            ql.append(qi); kl.append(ki); vl.append(vi)
        qs = _merge_modalities(ql, modality_masks).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        ks = _merge_modalities(kl, modality_masks).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        vs = _merge_modalities(vl, modality_masks).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        qs, ks = _apply_rotary_pos_emb(qs, ks, cos, sin)
        ks = _repeat_kv(ks, self.num_key_value_groups); vs = _repeat_kv(vs, self.num_key_value_groups)
        ao = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=attention_mask, dropout_p=self.attention_dropout if self.training else 0.0, is_causal=self.is_causal and attention_mask is None)
        ao = ao.transpose(1, 2).contiguous().view(bsz, q_len, -1).view(bsz*q_len, -1)
        ol = []
        for i in range(self.n_modalities):
            m = modality_masks[i]
            if m.sum()==0: ol.append(torch.empty(0, self.hidden_size, dtype=ao.dtype, device=ao.device)); continue
            t = ao[m]; t = self.o_projs[i](t); t = self.expert_norms[i](t); ol.append(t)
        return _merge_modalities(ol, modality_masks).view(bsz, q_len, -1), None

class MoTDecoderLayer(nn.Module):
    def __init__(self, base_layer, layer_idx, n_modalities, mot_attn=False, mot_ffn=True):
        super().__init__()
        self.layer_idx = layer_idx; self.n_modalities = n_modalities
        self.input_layernorm = base_layer.input_layernorm; self.post_attention_layernorm = base_layer.post_attention_layernorm
        self.self_attn = MoTAttention(base_layer.self_attn, layer_idx, n_modalities) if mot_attn else base_layer.self_attn
        self.mlp = MoTFFN(base_layer.mlp, n_modalities) if mot_ffn else base_layer.mlp
    def forward(self, hidden_states, position_embeddings, attention_mask, modality_masks, **kw):
        r = hidden_states; h = self.input_layernorm(hidden_states)
        if isinstance(self.self_attn, MoTAttention): ao, _ = self.self_attn(h, position_embeddings, attention_mask, modality_masks)
        else: ao, _ = self.self_attn(hidden_states=h, position_embeddings=position_embeddings, attention_mask=attention_mask, **kw)
        h = r + ao; r = h; h = self.post_attention_layernorm(h)
        bsz, sl, d = h.shape
        if isinstance(self.mlp, MoTFFN): fo = self.mlp(h.view(bsz*sl, d), modality_masks).view(bsz, sl, d)
        else: fo = self.mlp(h)
        return r + fo

# ──────────────────────────────── MoE Classes ────────────────────────────────

class MoEFFN(nn.Module):
    def __init__(self, base_mlp, n_experts, top_k):
        super().__init__(); self.n_experts = n_experts; self.top_k = top_k
        self.experts = nn.ModuleList([copy.deepcopy(base_mlp) for _ in range(n_experts)])
        self.router = nn.Linear(base_mlp.hidden_size, n_experts, bias=False)
        dt = next(base_mlp.gate_proj.parameters()).dtype; dv = next(base_mlp.gate_proj.parameters()).device
        self.expert_norms = nn.ModuleList([nn.RMSNorm(base_mlp.hidden_size, eps=1e-6).to(dtype=dt, device=dv) for _ in range(n_experts)])
    def forward(self, hidden_states):
        n, d = hidden_states.shape; rl = self.router(hidden_states); tg, ti = rl.topk(self.top_k, dim=-1)
        rp = F.softmax(rl, dim=-1); tp = rp.gather(1, ti)
        if self.top_k == 1: tp = tp.squeeze(-1); ti = ti.squeeze(-1)
        em = F.one_hot(ti.squeeze(-1) if self.top_k==1 else ti[:,0], num_classes=self.n_experts).float()
        fp = em.sum(0)/(n or 1); pp = rp.mean(0); lb = (fp*pp).sum()*self.n_experts
        eo, ems = [], []
        for i in range(self.n_experts):
            m = (ti == i) if self.top_k==1 else (ti[:,0]==i); ems.append(m)
            if m.sum()==0: eo.append(torch.empty(0, d, dtype=hidden_states.dtype, device=hidden_states.device)); continue
            x = hidden_states[m]
            if self.top_k==1: x = x * tp[m].unsqueeze(-1)
            x = self.experts[i](x); x = self.expert_norms[i](x); eo.append(x)
        return _merge_modalities(eo, ems), lb

class MoEDecoderLayer(nn.Module):
    def __init__(self, base_layer, layer_idx, n_experts, top_k):
        super().__init__(); self.layer_idx = layer_idx
        self.input_layernorm = base_layer.input_layernorm; self.post_attention_layernorm = base_layer.post_attention_layernorm
        self.self_attn = base_layer.self_attn; self.mlp = MoEFFN(base_layer.mlp, n_experts, top_k)
    def forward(self, hidden_states, position_embeddings, attention_mask, **kw):
        r = hidden_states; h = self.input_layernorm(hidden_states)
        ao, _ = self.self_attn(hidden_states=h, position_embeddings=position_embeddings, attention_mask=attention_mask, **kw)
        h = r + ao; r = h; h = self.post_attention_layernorm(h)
        bsz, sl, d = h.shape; fo, lb = self.mlp(h.view(bsz*sl, d)); h = r + fo.view(bsz, sl, d)
        return h, lb

# ──────────────────────────────── Model Conversion ────────────────────────────────

def _get_language_model(model):
    vl = model
    while hasattr(vl, 'model') and not hasattr(vl, 'visual'):
        vl = vl.model
    return vl.language_model

def convert_to_mot(model, n_modalities=4):
    lm = _get_language_model(model)
    for idx, layer in enumerate(lm.layers):
        lm.layers[idx] = MoTDecoderLayer(layer, idx, n_modalities)
    print(f"[MoT] Converted {len(lm.layers)} layers to {n_modalities}-modality")

def convert_to_moe(model, n_experts=4, top_k=1):
    lm = _get_language_model(model)
    for idx, layer in enumerate(lm.layers):
        lm.layers[idx] = MoEDecoderLayer(layer, idx, n_experts, top_k)
    print(f"[MoE] Converted {len(lm.layers)} layers to {n_experts}-expert, top_k={top_k}")

# ──────────────────────────────── LoRA ────────────────────────────────

def apply_lora(model, r=8, alpha=16, dropout=0.05):
    from peft import get_peft_model, LoraConfig, TaskType
    for p in model.parameters(): p.requires_grad = False
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=r".*\.(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj)", bias="none")
    model = get_peft_model(model, cfg)
    print(f"[LoRA] Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")
    return model

# ──────────────────────────────── Helpers ────────────────────────────────

def _make_causal_mask(am, dtype_hint, seq_len):
    bsz = am.shape[0]; dev = am.device
    md = dtype_hint if dtype_hint.is_floating_point else torch.float32
    fm = torch.finfo(md).min; mv = torch.tensor(fm, dtype=md, device=dev)
    pm = (torch.tensor(1.0, dtype=md, device=dev) - am[:, None, None, :].to(md)) * mv
    cm = torch.full((seq_len, seq_len), fm, device=dev, dtype=md).triu(1)[None, None, :, :].expand(bsz, 1, -1, -1)
    return cm + pm

def _model_forward(model, input_ids, attention_mask, labels, method, modality_masks,
                   position_ids, pixel_values, image_grid_thw, lb_coef=0.01):
    vl = model
    while hasattr(vl, 'model') and not hasattr(vl, 'visual'):
        vl = vl.model
    bsz, seq_len = input_ids.shape

    pooler_output = None; deepstack_features = None; vpm = None
    if pixel_values is not None and image_grid_thw is not None:
        vo = vl.visual(pixel_values, image_grid_thw)
        pooler_output = vo.pooler_output; deepstack_features = vo.deepstack_features
        vpm = (input_ids == vl.config.image_token_id)

    lm = vl.language_model
    hs = lm.embed_tokens(input_ids)
    if pooler_output is not None:
        hs = hs.view(bsz*seq_len, -1); nh = hs.clone()
        nh[vpm.view(-1)] = pooler_output.to(dtype=hs.dtype, device=hs.device)
        hs = nh.view(bsz, seq_len, -1)

    pe = lm.rotary_emb(hs, position_ids)
    mask_4d = _make_causal_mask(attention_mask, hs.dtype, seq_len)

    total_lb = 0.0
    for layer_idx, layer in enumerate(lm.layers):
        if isinstance(layer, MoTDecoderLayer):
            hs = layer(hs, position_embeddings=pe, attention_mask=mask_4d, modality_masks=modality_masks)
        elif isinstance(layer, MoEDecoderLayer):
            hs, lb = layer(hs, position_embeddings=pe, attention_mask=mask_4d)
            total_lb += lb
        else:
            hs = layer(hs, position_embeddings=pe, attention_mask=mask_4d)

        if deepstack_features is not None and layer_idx < len(deepstack_features):
            hs = hs.clone(); hf = hs.view(bsz*seq_len, -1)
            hf[vpm.view(-1)] += deepstack_features[layer_idx].to(dtype=hs.dtype, device=hs.device)
            hs = hf.view(bsz, seq_len, -1)

    if hasattr(lm, 'norm'): hs = lm.norm(hs)
    lh = model.lm_head if hasattr(model, 'lm_head') else vl.lm_head if hasattr(vl, 'lm_head') else lm.get_output_embeddings()
    logits = lh(hs)

    loss = None
    if labels is not None:
        sl = logits[..., :-1, :].contiguous(); st = labels[..., 1:].contiguous()
        loss = F.cross_entropy(sl.view(-1, sl.size(-1)), st.view(-1), ignore_index=-100)

    return {"loss": loss, "logits": logits, "lb_loss": total_lb}

# ──────────────────────────────── Eval ────────────────────────────────

@torch.no_grad()
def evaluate(model, dataloader, args, device, method, processor):
    model.eval(); total_loss = 0.0; nb = 0
    dm = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    cd = dm.get(args.precision, torch.float16)
    for batch in dataloader:
        iid = batch["input_ids"].to(device); am = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        pv = batch.get("pixel_values"); igt = batch.get("image_grid_thw")
        if pv is not None: pv = pv.to(device)
        if igt is not None: igt = igt.to(device)
        pid = torch.arange(iid.shape[1], device=device).view(1, -1).expand(iid.shape[0], -1)

        if method in ("mot",):
            mm = create_modality_masks_4way(iid, processor)
        else:
            mm = [torch.ones(iid.numel(), dtype=torch.bool, device=device) for _ in range(4)]

        with torch.amp.autocast("cuda", dtype=cd, enabled=(args.precision!="fp32")):
            out = _model_forward(model, iid, am, labels, method, mm, pid, pv, igt)
            total_loss += out["loss"].item(); nb += 1
    model.train()
    return total_loss / max(1, nb)

# ──────────────────────────────── Training Args ────────────────────────────────

@dataclass
class TrainArgs:
    model_name: str = "/home/tan0118/Qwen3-VL-2B-Instruct"
    method: str = "mot"
    n_modalities: int = 2; n_experts: int = 2; top_k: int = 1; lb_coef: float = 0.01
    precision: str = "fp16";     grad_ckpt: bool = True; use_lora: bool = True
    lora_r: int = 4; lora_alpha: int = 8; lora_dropout: float = 0.05
    output_dir: str = "./mot_qwen3vl_vividha_output"
    num_epochs: int = 4; batch_size: int = 1; grad_accum: int = 4
    lr: float = 2e-4; wd: float = 0.01; warmup_ratio: float = 0.03
    max_length: int = 1024; max_grad_norm: float = 1.0; log_interval: int = 30
    max_train_samples: int = 2000; val_ratio: float = 0.1; seed: int = 42

# ──────────────────────────────── Main ────────────────────────────────

def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {torch.cuda.get_device_name(0)}, {total_vram:.1f}GB", flush=True)
    print(f"[Config] method={args.method}, n_modalities/expert={args.n_modalities}, {args.num_epochs} epochs, {args.max_train_samples} samples", flush=True)

    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    if processor.tokenizer.pad_token is None: processor.tokenizer.pad_token = processor.tokenizer.eos_token
    dm = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    cd = dm.get(args.precision, torch.float16)

    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=cd, trust_remote_code=True, device_map=None)
    if args.grad_ckpt: model.gradient_checkpointing_enable()

    if args.method == "mot": convert_to_mot(model, args.n_modalities)
    elif args.method == "moe": convert_to_moe(model, args.n_experts, args.top_k)

    if args.grad_ckpt: model.gradient_checkpointing_enable()
    if args.use_lora: model = apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    else:
        for p in model.parameters(): p.requires_grad = True

    model = model.to(device); model.train()
    torch.cuda.empty_cache(); gc.collect()

    print("[Data] Loading cached Vividha-4...", flush=True)
    train_samples = load_vividha_samples(args.max_train_samples)
    val_samples = load_vividha_val_samples()
    tr = VividhaMultiModalDataset(train_samples, processor, max_length=256)
    va = VividhaMultiModalDataset(val_samples, processor, max_length=256)
    nt, nv = len(train_samples), len(val_samples)
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=vividha_collate)
    vl = DataLoader(va, batch_size=args.batch_size, shuffle=False, collate_fn=vividha_collate)
    print(f"  Train/Val: {nt}/{nv}, batches/epoch: {len(tl)}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    ts = len(tl) * args.num_epochs // args.grad_accum; ws = int(ts * args.warmup_ratio)
    def ll(step):
        if step < ws: return float(step)/max(1, ws)
        p = float(step - ws)/max(1, ts - ws); return max(0.0, 0.5*(1.0+math.cos(math.pi*p)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, ll)
    scaler = None  # disable AMP scaler to prevent VRAM creep from grad accumulation
    os.makedirs(args.output_dir, exist_ok=True)

    print("[Eval] Skipping initial eval (large Vividha sequences) - will eval after training", flush=True)
    vb = None

    print(f"\n[Training] {ts} steps...\n" + "="*50, flush=True)
    gs = 0; tl_sum = 0.0; st = time.time()

    for ep in range(args.num_epochs):
        el = 0.0; opt.zero_grad()
        for bi, batch in enumerate(tl):
            iid = batch["input_ids"].to(device); am = batch["attention_mask"].to(device); lbs = batch["labels"].to(device)
            pv = batch.get("pixel_values"); igt = batch.get("image_grid_thw")
            if pv is not None: pv = pv.to(device)
            if igt is not None: igt = igt.to(device)
            pid = torch.arange(iid.shape[1], device=device).view(1, -1).expand(iid.shape[0], -1)

            if args.method == "mot":
                mm = create_modality_masks_4way(iid, processor)
            else:
                mm = [torch.ones(iid.numel(), dtype=torch.bool, device=device) for _ in range(4)]

            with torch.amp.autocast("cuda", dtype=cd, enabled=(args.precision!="fp32")):
                out = _model_forward(model, iid, am, lbs, args.method, mm, pid, pv, igt)
                loss = (out["loss"] + (args.lb_coef * out.get("lb_loss", 0) if args.method=="moe" else 0)) / args.grad_accum

            loss.backward()
            el += loss.item() * args.grad_accum
            del loss, out
            torch.cuda.empty_cache()

            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                sch.step(); opt.zero_grad(); gs += 1; tl_sum += el

                if gs % args.log_interval == 0:
                    et = time.time() - st; avg = tl_sum/gs if gs > 0 else 0
                    lr = sch.get_last_lr()[0]; mu = torch.cuda.memory_allocated(0)/1e9; mr = torch.cuda.memory_reserved(0)/1e9
                    print(f"  Step {gs:5d}/{ts} | Loss: {avg:.4f} | LR: {lr:.2e} | VRAM: {mu:.1f}/{mr:.1f}GB | {et/60:.1f}m", flush=True)
                el = 0.0

                # GC every 50 steps to prevent VRAM accumulation
                if gs % 50 == 0:
                    torch.cuda.empty_cache(); gc.collect()

        torch.cuda.empty_cache(); gc.collect()

    fd = os.path.join(args.output_dir, "final"); os.makedirs(fd, exist_ok=True)
    model.save_pretrained(fd); processor.tokenizer.save_pretrained(fd)
    print(f"\n+ Saved to {fd}", flush=True)

    torch.cuda.empty_cache(); gc.collect()
    print("[Eval] Computing final val loss...", flush=True)
    va = evaluate(model, vl, args, device, args.method, processor)
    print(f"\n[Eval] Final Val Loss: {va:.4f}", flush=True)
    print(f"  Total time: {(time.time()-st)/60:.1f} min | Avg train loss: {tl_sum/max(1, gs):.4f}", flush=True)
    print(f"  Total time: {(time.time()-st)/60:.1f} min | Avg loss: {tl_sum/max(1, gs):.4f}", flush=True)
    print(f"  Total time: {(time.time()-st)/60:.1f} min | Avg loss: {tl_sum/max(1, gs):.4f}")


def parse_args():
    p = argparse.ArgumentParser(description="Vividha-4 MoT/MoE/Dense Training")
    p.add_argument("--method", type=str, default="mot", choices=["mot", "moe", "dense"])
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_train_samples", type=int, default=2000)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="./mot_qwen3vl_vividha_output")
    p.add_argument("--precision", type=str, default="fp16")
    raw = p.parse_args()
    return TrainArgs(method=raw.method, num_epochs=raw.num_epochs, batch_size=raw.batch_size,
                     grad_accum=raw.grad_accum, max_train_samples=raw.max_train_samples,
                     lr=raw.learning_rate, log_interval=raw.log_interval, seed=raw.seed,
                     output_dir=raw.output_dir, precision=raw.precision)


if __name__ == "__main__":
    main(parse_args())
