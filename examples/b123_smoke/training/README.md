# B1 / B2 / B3 试跑训练集

本目录包含试跑使用的全部 10 个训练样本（`ref_1`–`ref_10`）。每个样本目录含方法正文 `content.md`、图注 `caption.txt` 和原图 `reference.jpg`。它们来自 [PaperBananaBench](https://huggingface.co/datasets/dwzhu/PaperBananaBench) 的 `diagram/ref` 切分；上游数据集标注 Apache-2.0，原图和论文文字的版权仍归各原作者。本目录不包含留出的验证样本 `test_0`。

## 生成训练清单

从仓库根目录运行（仅需 Python 标准库）：

```sh
python examples/b123_smoke/training/prepare_train.py --out runs/b123_training
```

脚本复制本目录的 30 个训练文件，并从 NeurIPS 2025 官方索引补齐另 10 个 `abstract.md`，用 SHA-256 校验它们与本次试跑所用的摘要一致。生成的 `runs/b123_training/train.json` 可直接传给 `scripts/b1_learn.py` 或 `scripts/train_b3.py` 的 `--data`。摘要没有随仓库转载；B1/B3 的训练加载不需要摘要，可加 `--without-abstracts` 离线生成训练清单。B2 不在这些样本上训练跨样本经验库。

## 样本出处

| 样本 | 论文（NeurIPS 2025） | 原图 |
| --- | --- | --- |
| [`ref_1`](train/ref_1) | [ε-Seg: Sparsely Supervised Semantic Segmentation of Microscopy Data](https://neurips.cc/virtual/2025/poster/115837) | Figure 1 |
| [`ref_2`](train/ref_2) | [X²-DFD: A Framework for eXplainable and eXtendable Deepfake Detection](https://neurips.cc/virtual/2025/poster/115622) | Figure 3 |
| [`ref_3`](train/ref_3) | [STRCMP: Integrating Graph Structural Priors with Language Models for Combinatorial Optimization](https://neurips.cc/virtual/2025/poster/117663) | Figure 2 |
| [`ref_4`](train/ref_4) | [3D Gaussian Splatting based Scene-independent Relocalization with Unidirectional and Bidirectional Feature Fusion](https://neurips.cc/virtual/2025/poster/116876) | Figure 2 |
| [`ref_5`](train/ref_5) | [3DLLM-Mem: Long-Term Spatial-Temporal Memory for Embodied 3D Large Language Model](https://neurips.cc/virtual/2025/poster/115898) | Figure 3 |
| [`ref_6`](train/ref_6) | [4D-LRM: Large Space-Time Reconstruction Model From and To Any View at Any Time](https://neurips.cc/virtual/2025/poster/120016) | Figure 3 |
| [`ref_7`](train/ref_7) | [4KAgent: Agentic Any Image to 4K Super-Resolution](https://neurips.cc/virtual/2025/poster/118816) | Figure 2 |
| [`ref_8`](train/ref_8) | [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](https://neurips.cc/virtual/2025/poster/115225) | Figure 2 |
| [`ref_9`](train/ref_9) | [A Dynamic Learning Strategy for Dempster-Shafer Theory with Applications in Classification and Enhancement](https://neurips.cc/virtual/2025/poster/119965) | Figure 1 |
| [`ref_10`](train/ref_10) | [A Snapshot of Influence: A Local Data Attribution Framework for Online Reinforcement Learning](https://neurips.cc/virtual/2025/poster/115685) | Figure 1 |

数据集引用：Zhu et al., [PaperBanana: Automating Academic Illustration for AI Scientists](https://arxiv.org/abs/2601.23265)。参见 [Apache-2.0 许可文本](Apache-2.0.txt)。
