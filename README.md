# CASSR

**Context-Anchored Sequential Semantic Reconstruction** · English | [简体中文](README.zh-CN.md)

PyTorch backbone for *Depression recognition via multimodal sequential semantic reconstruction network*. [Read the paper in *Information Fusion*](https://doi.org/10.1016/j.inffus.2026.104892).

Video, audio, and text from the same interview response can convey different cues. CASSR uses an embedding of the question as a context anchor. Its Context-Guided Multimodal Interactive Topological Navigator (CGMITN) assigns sample-specific weights to all six modality orderings. Each ordering applies two Context-Modulated Residual Attention (CMRA) blocks, and the weighted trajectory representations feed a classifier.

![CASSR overview showing the inputs, CGMITN routing, the six candidate trajectories, and the classification head](assets/cassr-overview.svg)

*Original schematic of the released backbone. See the paper's Section 3 for the full architecture.*

## Quick start

Use Python 3.10 or later and run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m examples.smoke_test
```

The CPU smoke test uses synthetic tensors. Provide one pooled vector per sample and modality, plus one question embedding per sample, when using the backbone in your own pipeline.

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

`contrastive_weight=0.2` is an example setting. The objective uses Focal Loss with `gamma=2.0`, trajectory orthogonality with weight `0.1`, and supervised contrastive loss on the weighted embedding with temperature `0.07` (Sections 3.4 and 5.1). The orthogonality term sums the 15 absolute pairwise cosines for each sample and averages across the batch. The contrastive term sums over anchors with at least one positive example.

## Tensor interface

`B` is batch size, `H` is the shared latent dimension, `C` is the context dimension, and `K` is the number of classes. Pass floating-point `video`, `audio`, and `text` tensors of shape `[B, H]` and a floating-point `context` tensor of shape `[B, C]`.

| `result` field | Shape | Meaning |
| --- | --- | --- |
| `logits` | `[B, K]` | Classification logits |
| `embedding` | `[B, H]` | Weighted unified feature |
| `route_logits` | `[B, 6]` | CGMITN scores before softmax |
| `route_weights` | `[B, 6]` | Soft weights used to combine candidates |
| `trajectory_embeddings` | `[B, 6, H]` | Candidate features after the second CMRA stage |
| `stage1_corrections`, `stage2_corrections` | `[B, 6, H]` each | CMRA correction vectors before residual addition |

The route dimension follows the order `V→A→T`, `V→T→A`, `A→V→T`, `A→T→V`, `T→V→A`, `T→A→V`. Pass `linear_temperature(epoch)` once per epoch for the schedule in Section 3.3. The zero-based endpoints are `0 → 1.0` and `49 → 0.1`.

## Implementation and scope

- **CMRA (Section 3.2, Eqs. 1–4).** FiLM modulates the query using the question embedding, and projected keys and values come from the incoming modality. With one pooled support vector, each head has a single attention score, whose softmax is 1. The query therefore does not change the attention output through attention weights in this tensor interface. The question embedding also enters CGMITN directly and can change the trajectory weights.
- **CGMITN (Section 3.3, Eqs. 5–7).** Training samples Gumbel noise and uses soft trajectory weights. Evaluation defaults to deterministic softmax of the trajectory logits divided by `tau`, a release choice for repeatable inference. Pass `sample_gumbel=True` during evaluation to enable noise.
- **Release boundary.** The code covers latent-space fusion, classification, the objective helpers, and the synthetic example. This standalone implementation follows the paper's method equations. Its synthetic test checks the implementation on generated inputs. Reproducing the reported scores requires the original experimental inputs and protocol.

## Citation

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
