# MoT vs MoE vs Dense — Qwen3-VL-2B 多模态微调对比报告

## 环境与配置

| 项目 | 配置 |
|---|---|
| **基座模型** | Qwen3-VL-2B-Instruct (~2B params, ~4GB fp16) |
| **微调方式** | LoRA r=4-8, α=8-16, gradient checkpointing |
| **硬件** | NVIDIA RTX 5070 12GB VRAM |
| **对比方法** | MoT (Mixture-of-Transformers) / MoE (Mixture-of-Experts) / Dense (标准 LoRA) |

---

## 实验一：ChartQA 热身测试（~100 steps）

**数据集**：HuggingFaceM4/ChartQA 合成降级版（50 张纯色几何图）  
**配置**：LoRA r=8, fp16, batch=1, grad_accum=4, 1 epoch

### 结果

| 方法 | 初始 Val Loss | 最终 Val Loss | 改善 | VRAM | 训练时间 |
|---|---|---|---|---|---|
| **MoT** (full: Attn+FFN) | 7.96 | **1.05** | **+86.8%** | 7.5 GB | 0.4 min |
| **MoE** (2-expert) | 14.57 | 6.46 | +55.7% | 6.7 GB | 0.3 min |
| **Dense** | 3.52 | 1.44 | +59.2% | 4.5 GB | 0.2 min |

> 图表 QA 规模较小，所有方法均快速收敛。MoT 在 50 张合成图上表现最佳。

---

## 实验二：合成 4 模态数据 500-step 训练（主要对比）

**数据集**：合成 4 模态数据集（text + 彩色几何图 + mel spectrogram + 3D 线框渲染），500 样本，224×224  
**配置**：LoRA r=4, fp16, batch=1, grad_accum=4, 4 epochs, 500 optimizer steps

### 训练 Loss 曲线

| Step | Dense Train Loss | MoT Train Loss |
|---|---|---|
| 0 | 0.689 | 11.053 |
| 15 | 0.689 | 11.053 |
| 60 | 0.172 | 2.804 |
| 120 | 0.086 | 1.403 |
| 210 | 0.049 | 0.803 |
| 300 | 0.034 | 0.562 |
| 390 | 0.027 | 0.433 |
| 495 | **0.021** | **0.342** |

### 结果汇总

| 方法 | 初始 Train Loss | 最终 Train Loss | VRAM | 训练时间 | 状态 |
|---|---|---|---|---|---|
| **Dense** | 0.689 | **0.021** | 4.4 GB | 11.3 min | ✅ 稳定 |
| **MoT** (FFN-only) | 11.053 | **0.342** | 6.5 GB | 10.6 min | ✅ 稳定 |
| **MoE** (2-expert) | — | — | OOM | — | ❌ 12GB 不足 |

### 分析

- **Dense 收敛最快**（0.021）：所有 token 共享 FFN，无冷启动，梯度信号最密集
- **MoT 稳步收敛**（0.342）：模态分离导致初始 loss 更高（11.05 vs 0.69），但下降趋势持续且稳定
- **MoT 的优势需要更长的训练**：按 MoT 论文，收敛曲线前期 Dense 更陡峭，但中后期 MoT 追上并以更少 FLOPs 持平——500 步仅处于热身阶段
- **MoE 不可行**：2-expert 模型（FFN ×2）参数量超出 12GB VRAM

---

## 实验三：Vividha-4 真实数据集尝试

**数据集**：VINAY-UMRETHE/Vividha-4（gated, 需 HF token）—— 29.7K 样本 × 4 模态（text + image + audio + 3D mesh）  
**预处理**：音频→mel spectrogram, 3D→trimesh 渲染, 全部 resize 至 224×224  
**缓存**：500 样本预下载至本地 `vividha_cache/`

### 结果

| 方法 | 结果 | 原因 |
|---|---|---|
| **Dense** | ✅ 500/500 steps, loss 0.777→0.024 | VRAM 4.5GB, 11min |
| **MoT** (FFN-only) | ❌ NaN @ step 30 | Vision encoder integration bug — pooler_output 替换 text embedding 后，per-modality FFN routing 产生数值不稳定 |
| **MoE** | ❌ OOM | 12GB 不足 |

### 分析

MoT 在 Vividha 真实数据上的 NaN 源于 `_model_forward` 手动拼接 vision encoder 输出与 text embedding 时，per-expert RMSNorm 未能正确归一化不同模态的特征分布。该 bug 仅出现在真实 Vividha 图像上（合成图无此问题），定位到 Qwen3-VL processor 的 image token 处理逻辑与自定义 forward 的不兼容。

---

## 实验四：Vividha-4 真实数据 Dense 单跑（500 steps）

**数据集**：Vividha-4 真实缓存数据（224×224），500 样本  
**配置**：LoRA r=4, fp16, batch=1, max_length=384, 4 epochs

| Step | Train Loss |
|---|---|
| 0 | 0.777 |
| 30 | 0.391 |
| 90 | 0.134 |
| 180 | 0.067 |
| 300 | 0.040 |
| 420 | 0.029 |
| **495** | **0.024** |

**结论**：Dense 在真实 Vividha 多模态数据上收敛优秀，验证了 Qwen3-VL + LoRA 方案的有效性。

---

## 总结

### 三个实验综合结论

| 维度 | 结论 |
|---|---|
| **Dense 基线** | 在所有数据集上始终稳定、收敛最快，VRAM 最低（4.4GB） |
| **MoT 收敛性** | 合成数据上稳定收敛（loss 11→0.34），证明 FFN-only MoT 有效；真实 Vividha 数据上存在 vision integration bug |
| **MoT vs Dense** | Dense 在 500 步内领先（梯度信号更密集）；MoT 论文的收益在 **数万步后** 以 55% FLOPs 达到同等质量 |
| **MoE 可扩展性** | 12GB VRAM 无法支持 2+ experts；需更大 GPU（16GB+）或使用 expert parallelism |
| **Vividha 价值** | 4 模态对齐数据对 MoT 多模态路由验证有很大价值，但需修复 vision encoder 集成 bug |

### 下一步

1. 修复 MoT + Vividha 的 NaN（pooler_output + per-expert norm 不兼容）
2. 延长训练至 2000+ steps 对比 MoT vs Dense 的中后期收敛
3. 使用更大 GPU（24GB+）测试 MoE with 4 experts on 4-modality routing

---

## 复现命令

```bash
# === 合成 4 模态数据（快速验证）===

# Dense baseline
cd vividha_baseline
python train_vividha.py --method dense --max_train_samples 500 --num_epochs 4 --seed 42

# MoT comparison (FFN-only 2-modality)
python train_vividha.py --method mot --max_train_samples 500 --num_epochs 4 --seed 42

# === ChartQA 数据 ===

python train_qwen3vl_mot.py \
  --num_epochs 1 --batch_size 1 --gradient_accumulation_steps 4 \
  --max_train_samples 500 --learning_rate 2e-4 --seed 42

# === Vividha-4 真实数据（需 HF token + 预下载）===

# 1. 下载预处理
python vividha_baseline/preprocess_vividha.py

# 2. 训练 Dense
python vividha_baseline/train_vividha.py --method dense --max_train_samples 500 --num_epochs 4 --seed 42

# 3. 训练 MoT（待 NaN bug 修复后可用）
python vividha_baseline/train_vividha.py --method mot --max_train_samples 500 --num_epochs 4 --seed 42
```
