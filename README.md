# figevo：A0 基线（固定 harness + 空经验库 + 不学习）

这是论文方法的“什么都没有”的基线。整套流程都在跑：规划、确定性实现、渲染、编辑循环、记录；
唯一缺的是**学习**：经验库始终为空，编辑记录下来但不用来更新任何东西。
后续的 A1–A5 只需要往 `library.py` 里加条目类型和更新算法，其余部分不动。

## 流程

```
论文方法文本 + 图注
   │
   ▼  规划器 P（LLM，随机）——结果缓存为 plan.json，回放时不再调用
场景图 S⁰（模型设计的坐标；连线只存关系）
   │
   ▼  Φ：应用经验（确定性，规划之后）——A0 中经验库为空
场景图 S + 溯源 prov
   │
   ▼  实现（确定性）：L 局部重排 → H 几何卫生 → 文字排版 → 连线路由
   ▼  渲染：同一份绘制清单同时输出 SVG 和 PNG
首次生成的图（first.*）——评测的就是它
   │
   ▼  编辑 agent（LLM）：看带 id 标签的图 + 元素表 + 几何报告，提出设计层面的类型化修改
   ▼  每次修改后重新实现、渲染，返回新图
最终图（final.*）+ 修改记录（edits.json：操作、类别、理由、成本）
   │
   ▼  学习器：A0 为空操作
```

## 目录

```
figevo/
  config.py     全部固定设置（字体、阈值、预算、调色板）
  scene.py      场景图：Element / Edge / Scene，校验，序列化
  textfit.py    固定字体文件的文字测量、换行、字号适配
  realize.py    确定性实现：布局提示推断、L、H、文字排版、连线路由
  render.py     绘制清单 → SVG / PNG（纯 Pillow，Windows/macOS/Linux 一致）
  checks.py     确定性检查：重叠、文字溢出、连线穿过元素、交叉、硬门槛 hard_ok
  edits.py      修改代数：15 种设计层操作 + 6 个设计类别 + 成本
  library.py    经验库（A0 为空）与学习器接口（StaticLearner）
  llm.py        Anthropic / OpenAI 兼容接口 / Mock 客户端（只依赖 requests）
  loop.py       通用 agent 主循环：工具校验、重复调用检测、token 预算、上下文压缩
  planner.py    规划器提示词与工具（measure_text, submit_scene）
  editor.py     编辑 agent 提示词与工具（apply_edits, finish）
  data.py       样本读取（字段名别名可改）与流顺序
  pipeline.py   单个样本端到端 + 缓存与回放
  fonts/        固定字体 DejaVu Sans（含许可证）
scripts/
  demo_mock.py          离线端到端测试（不需要 API key）
  determinism_test.py   跨进程、不同哈希种子下的确定性测试
  run_baseline.py       在数据流上跑 A0
examples/
  sample.jsonl          一个虚构的玩具样本
  scene_example.json    对应的示例场景图
```

## 运行

```bash
pip install -r requirements.txt          # Python 3.10+

# 1) 离线自检：端到端 + 回放一致性
python scripts/demo_mock.py --out runs/mock_demo

# 2) 确定性测试（每台机器都跑一次，结果可以写进附录）
python scripts/determinism_test.py examples/scene_example.json --runs 5

# 3) 用 Claude 跑 A0（设置 ANTHROPIC_API_KEY）
python scripts/run_baseline.py --data data/train.jsonl --out runs/a0_seed0 \
    --provider anthropic --model <模型ID> --seed 0

# 4) 用开源模型（vLLM / SGLang 等 OpenAI 兼容服务）
python scripts/run_baseline.py --data data/train.jsonl --out runs/a0_open \
    --provider openai --base-url http://localhost:8000/v1 --model <模型ID>

# 只看首次生成、不跑编辑
python scripts/run_baseline.py ... --no-edit

# 给编辑 agent 提供其他论文的人类原图作为质量参照（不能用当前论文自己的原图）
python scripts/run_baseline.py ... --refs ref1.png ref2.png

# 首次规划就看参考图；需要支持图像输入的模型，换新 --out 做独立对比
python scripts/run_baseline.py ... --planner-refs ref1.png ref2.png
```

在规划或编辑循环中按 Ctrl+C 会以 `interrupted` 停止。已完成的编辑会记录到 `edits.json`，
中断样本不会写入 `stream.jsonl`。重跑同一个 `--out` 会重试该样本，不会接着执行上次的编辑；
如果已有 `plan.json` 且规划参考图没变，默认直接回放，不再调用规划器。
`--planner-refs` 只影响首次规划，`--refs` 只影响编辑。两者都只能使用其他论文的图；当前样本的作者原图只用于评测。

规划器和编辑器共用 `run_tool_loop`，各自的轮数上限由 `Config.planner_max_turns` 和
`Config.editor_max_turns` 配置，`Config.loop_token_budget` 对每个循环单独累计模型返回的输入和输出用量。
预算用完后不再请求下一轮；单次请求仍可能超出剩余预算。工具主动结束、模型停止调用工具和重复调用检测
也是停止条件。程序调用 `run_sample` 时可传入 `cancel=threading.Event()`，在请求和工具调用之间取消。

## 数据格式

每行一个 JSON，至少要有方法文本和图注。字段名不一致时改 `data.py` 里的 `FIELD_ALIASES`：

```json
{"id": "test_100", "method": "...", "caption": "...", "category": "Agent & Reasoning",
 "gt_image": "images/test_100.png", "aspect": 2.0}
```

`gt_image`（人类原图）**永远不会传给规划器**。它只给评测器用，以及在训练集上给评审 agent 用。
`aspect` 可选；给了就按它设定画布宽高比，所有方法（包括基线）要用同一种设置。

## 输出

`<out>/samples/<id>/` 下：

| 文件 | 内容 |
|---|---|
| `plan.json` | 缓存的规划结果 S⁰ 与规划器信息（提示词哈希、轮数、token） |
| `first.svg / first.png / first_ids.png / first_scene.json` | 首次生成的图（`_ids` 为带 id 标签版本，只给编辑 agent 看） |
| `edits.json` | 每次修改：轮次、操作、类别、理由、参数、成本、影响的容器 |
| `final.*` | 编辑后的图 |
| `planner_log.jsonl / editor_log.jsonl` | 每一轮的工具调用与 token |
| `record.json` | 汇总：检查结果、修改成本、按类别统计、耗时 |

`<out>/stream.jsonl` 每行一个样本的 `record`，`run_config.json` 记录全部参数与流顺序。

## 固定与可进化的边界

只有经验库（`library.py` 中的 Entry）可以进化，其余全部固定：

| 组件 | 实现位置 | 状态 |
|---|---|---|
| 主循环、停止条件、重复调用检测 | `loop.py` | 固定 |
| 上下文：提示词、论文文本截断、图片压缩（只保留最新渲染和参照图） | `planner.py` `editor.py` `loop.py` | 固定 |
| 工具与参数校验（修改代数即工具参数） | `edits.py` `planner.py` `editor.py` | 固定 |
| 执行环境：固定字体、确定性实现与渲染 | `fonts/` `realize.py` `render.py` | 固定 |
| 缓存、回放、日志、token 统计 | `pipeline.py` | 固定 |
| 经验（素材、改写规则、布局模板） | `library.py` | **唯一可进化部分（A0 为空）** |

两条约定，论文的核心论证依赖它们，改代码时不要破坏：

1. **经验永远不进入模型的上下文。** 它由 `ExperienceLibrary.apply` 在规划之后执行。
   每次运行都记录规划器和编辑器系统提示词的哈希（`prompt_sha`），可以证明提示词全程不变。
2. **编辑 agent 永远看不到 `prov`。** 它只看到渲染图、元素 id 和元素表。

## 还没做的部分

- 训练集上的两个评审 agent：对照**本篇**人类原图找设计差距；指出“像 AI 画的”地方。
- 经验条目的具体执行（模板匹配、改写规则的条件语言、素材检索与生图）和学习器 A1–A5。
- 留出评审的评测脚本（PaperBananaBench 对比协议 + AI/人类可分辨度）。
- 栅格素材目前用占位框显示；接入生图模型后在 `visual.asset_path` 填图片路径即可渲染。
- 路由不做全局避障：连线穿过元素会被 `checks.py` 报告，但不会被自动修正。
- SVG 文字使用 DejaVu Sans；在没装这个字体的机器上查看 SVG 可能有细微差别，
  需要时把 `Config.embed_font_in_svg` 设为 True（文件会大约 700 KB）。
