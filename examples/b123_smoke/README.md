# B1 / B2 / B3 试跑产物

训练集为 `ref_1` 至 `ref_10`，见[训练数据、出处和复现步骤](training/README.md)。`test_0` 是独立验证样本；其作者原图和方法正文未随本训练集发布。本目录不包含本机接口配置。

| 条件 | 公开内容 | 本次观察 |
| --- | --- | --- |
| B1 | [可加载经验库](b1/library.json)、[代表性重建素材](b1/reconstructed_assets.png)、[验证图](b1/test_0.png) | 12 个矢量素材、10 套样式、14 条样式约定；验证图复用了公式图标 `ast_007` 和样式 `sty_001`。 |
| B2 | [门槛摘要](b2/gate_summary.json)、[编辑记录](b2/edits.json)、[验证图](b2/test_0.png) | B2 不训练跨样本库。本次首图通过门槛，内部评分为 8，没有发生编辑。 |
| B3 | [逐篇训练摘要](b3/stream.jsonl)、[候选规则示例及归纳摘要](b3/induction_summary.json)、[最终规则库](b3/library_final.json) | 共接受 25 组单图编辑，形成 48 个规则候选；没有候选达到至少两篇论文共同支持的门槛，最终规则库为空。B3 验证图与 B2 像素相同，复用同一个 PNG。 |

![B1 代表性矢量素材](b1/reconstructed_assets.png)

B1 素材验收使用 `deepseek-v4-pro`；规划、重建、B2/B3 审图和编辑都使用 GPT。可以将 `b1/library.json` 传给 `scripts/run_condition.py` 的 `--library` 参数，搭配自己的数据和模型配置生成新图。

[五项配对评审](evaluation.json)保存了 GPT 在两种呈现顺序下的原始判定。`Faithfulness`、`Conciseness`、`Readability`、`Aesthetics`、`Overall` 按胜、平、负记 `100`、`50`、`0`，两种顺序冲突则记平。三种条件在唯一的验证样本上都得 100，不能据此判断三者优劣。
