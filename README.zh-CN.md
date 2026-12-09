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

## 序列输入

若希望问题嵌入调节**同一后续模态内部**的信息选择，可为该模态传入编码后的 token 序列 `[B, L, H]`。三种模态的序列长度可以不同，序列和池化向量可以混用。可选的 `video_padding_mask`、`audio_padding_mask`、`text_padding_mask` 为布尔张量 `[B, L]`，其中 `True` 表示填充位置。每个样本的每种模态至少要有一个有效 token。

```python
video_tokens = torch.randn(4, 8, 256)
video_padding = torch.zeros(4, 8, dtype=torch.bool)
video_padding[0, 5:] = True
result = model(video_tokens, audio, text, context, tau=0.1,
               video_padding_mask=video_padding)
```

CMRA 用 FiLM 调制当前轨迹状态形成单个查询，并将后续模态的有效 token 投影为键和值。当存在多个可区分的 token 时，更换问题嵌入可以改变注意力分配和校正量。掩码均值用于初始化各轨迹状态和提供 CGMITN 的模态输入。六条轨迹的表征与分类接口沿用原有形状。如果任务依赖时间顺序，可由编码器提供位置信息。

## 实现细节与发布范围

- **CMRA（第 3.2 节，式 1–4）。** 仍支持原有的池化向量接口。只有一个有效支持位置时，注意力权重为 1。三种模态均使用向量输入时，问题嵌入通过 CGMITN 的轨迹权重影响融合结果。
- **CGMITN（第 3.3 节，式 5–7）。** 训练时采样 Gumbel 噪声并使用软轨迹权重。为便于重复推理，本实现默认在评估时对轨迹 logits 除以 `tau` 后计算确定性的 softmax。评估时可传入 `sample_gumbel=True` 启用噪声采样。
- **发布范围。** 本仓库提供隐空间融合、分类、联合优化和合成输入测试。序列模式是在池化向量实现基础上的扩展，目前通过了合成输入测试。论文报告的分数未评估序列模式。参数名称及形状与上一版兼容。若要学习上下文敏感的注意力，请在序列模式下训练或微调。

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
