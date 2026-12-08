# CASSR

**上下文锚定的序贯语义重构**（Context-Anchored Sequential Semantic Reconstruction）· [English](README.md) | 简体中文

*Depression recognition via multimodal sequential semantic reconstruction network* 的 PyTorch 骨干网络实现。[阅读发表于 *Information Fusion* 的论文](https://doi.org/10.1016/j.inffus.2026.104892)。

在同一次访谈回答中，视频、音频和文本可能提供不同的判别线索。CASSR 以访谈问题的嵌入作为上下文锚，通过上下文引导的多模态交互拓扑导航器（CGMITN）为六种模态顺序分配样本特定的权重。每条轨迹经过两级上下文调制残差注意力（CMRA），加权汇总后的轨迹表征送入分类器。

![CASSR 骨干网络示意图，展示输入、CGMITN 路由、六条候选轨迹和分类头](assets/cassr-overview.svg)

*本仓库绘制的骨干网络示意图。完整架构见论文第 3 节。*

## 快速开始

使用 Python 3.10 或以上版本，在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python -m examples.smoke_test
```

CPU 冒烟测试使用合成张量。将骨干网络接入自己的流程时，请为每个样本提供三个经过编码和池化的模态向量，以及一个问题嵌入。

```python
import torch
from cassr import CASSR, cassr_loss, linear_temperature

torch.manual_seed(7)
model = CASSR(hidden_dim=256, context_dim=768, num_heads=4, num_classes=2)
video, audio, text = (torch.randn(4, 256) for _ in range(3))
context = torch.randn(4, 768)
labels = torch.tensor([0, 0, 1, 1])

model.train()
result = model(video, audio, text, context, tau=linear_temperature(0))
loss = cassr_loss(result, labels, contrastive_weight=0.2)
loss.total.backward()

model.eval()
with torch.inference_mode():
    result = model(video, audio, text, context, tau=0.1)
print(result.logits.shape)  # torch.Size([4, 2])
```

`contrastive_weight=0.2` 为示例设置。联合优化由聚焦参数为 `2.0` 的 Focal Loss、权重为 `0.1` 的轨迹正交损失，以及作用于加权后表征且温度为 `0.07` 的监督对比损失构成（第 3.4 和 5.1 节）。正交项先对每个样本的 15 个成对绝对余弦相似度求和，再对批次取均值。监督对比项对存在正样本的锚点求和。

## 张量接口

`B` 为批量大小，`H` 为共享隐空间维度，`C` 为上下文维度，`K` 为类别数。输入 `video`、`audio` 和 `text` 均为 `[B, H]` 浮点张量，`context` 为 `[B, C]` 浮点张量。

| `result` 字段 | 形状 | 含义 |
| --- | --- | --- |
| `logits` | `[B, K]` | 分类 logits |
| `embedding` | `[B, H]` | 加权统一表征 |
| `route_logits` | `[B, 6]` | softmax 前的 CGMITN 分数 |
| `route_weights` | `[B, 6]` | 汇总候选表征时使用的软权重 |
| `trajectory_embeddings` | `[B, 6, H]` | 第二级 CMRA 后的候选轨迹表征 |
| `stage1_corrections`、`stage2_corrections` | 各为 `[B, 6, H]` | 残差相加前的两级 CMRA 校正向量 |

轨迹维度依次为 `V→A→T`、`V→T→A`、`A→V→T`、`A→T→V`、`T→V→A`、`T→A→V`。按第 3.3 节的温度调度，每轮传入 `linear_temperature(epoch)` 的计算结果。轮次从 0 开始，第 0 轮为 `1.0`，第 49 轮为 `0.1`。

## 实现细节与发布范围

- **CMRA（第 3.2 节，式 1–4）。** FiLM 根据问题嵌入调制查询向量，键和值由后续模态的表征投影得到。每个注意力头只有一个池化后的支持向量时，单个注意力分数的 softmax 恒为 1，因此在此张量接口下，查询无法通过注意力权重改变输出。问题嵌入也直接进入 CGMITN，可以影响轨迹权重。
- **CGMITN（第 3.3 节，式 5–7）。** 训练时采样 Gumbel 噪声并使用软轨迹权重。为便于重复推理，本实现默认在评估时对轨迹 logits 除以 `tau` 后计算确定性的 softmax。评估时可传入 `sample_gumbel=True` 启用噪声采样。
- **发布范围。** 本仓库按论文中的方法公式实现隐空间融合、分类和联合优化，并提供合成输入示例，用于检验代码能否运行。复现论文中的分数需要原实验输入与评估流程。

## 引用

```bibtex
@article{liu2027cassr,
  title   = {Depression recognition via multimodal sequential semantic reconstruction network},
  author  = {Liu, Zhenyu and Zhang, Jun and Zhang, Haibo and Yuan, Jiaqian and Ding, Yi and Li, Gang and Ding, Zhijie and Chen, Qiongqiong and Zhang, Xin and Hu, Bin},
  journal = {Information Fusion},
  year    = {2027},
  volume  = {139},
  pages   = {104892},
  doi     = {10.1016/j.inffus.2026.104892}
}
```
