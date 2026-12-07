# figure_agent：从人类原图与修改中积累可执行的作图经验

B0、B1、B3 评测首次生成；B2、B4 评测门槛循环之后的图。各条件的组成见下文“模块与条件”。

本仓库提供 [B1/B2/B3 试跑产物](examples/b123_smoke/README.md)及其[十篇训练样本](examples/b123_smoke/training/README.md)。

## 流程

```
论文方法文本 + 图注
   │
   ▼  规划器 P（LLM）——配置与输入相同才复用 plan.json（所有条件共用）
场景图 S⁰（模型设计的坐标；连线只存关系）
   │
   ▼  Φ：应用经验（确定性，规划之后）：风格 → 约定 → 素材 → 规则；B0 为空
场景图 S + 溯源 prov
   │
   ▼  生图素材落地（只读/写缓存）→ 实现（确定性）：L 局部重排 → H 几何卫生 → 文字排版 → 连线路由
   ▼  渲染：同一份绘制清单同时输出 SVG 和 PNG
首次生成的图（first.*）──── B0 / B1 / B3 评测它
   │
   ▼  （B2 / B4）评审 → 编辑 → 复核通过才接纳 → … → 过门槛
最终图（final.*）
   │
   ▼  （训练时，B3 / B4）归因 → 记账 / 归纳规则 / 淘汰 → 下一篇用更新后的经验库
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
  shapes.py     形状语言（单位框路径 M L H V C Q Z）、内置形状、轮廓栅格化
  library.py    经验库：素材 / 风格 / 约定 / 规则，apply() 在规划后确定性执行并写 prov
  concepts.py   固定概念表 + 由标签确定性打概念
  glyph.py      参数化矢量 glyph 语言与编译器（素材）
  ops.py        编辑器与规则共用的 op 词表；场景描述（不含 prov）
  imagegen.py   生图接口（HTTP / mock）+ 缓存 + 生图素材落地
  assets/       B1：segment（SAM API / 本地兜底）、group（分组）、route（判别器）、
                reconstruct（矢量 / 生图 agent）、fidelity（验收）、learn（单篇流程与建库）
  gate/         B2：critic（评审、复核、门槛）、editor（提 op）、refine（接纳才保留的循环）
  evolve/       B3：attribution（候选 + 反事实回放）、learner（记账、归纳、淘汰）、train（训练流）
  cli.py        脚本共用参数（生图、分割）
  extract/      测色（colors）、风格聚合（aggregate）、风格选择（tfidf）；旧版清点流程（inventory/run）
  eval/         pages（gallery / 盲评页 / 标注表）、judge（成对评审、人类/生成判别、符号检验）
  llm.py        Anthropic / OpenAI 兼容接口 / Mock 客户端（只依赖 requests）
  loop.py       通用 agent 主循环：工具校验、重复调用检测、token 预算、上下文压缩
  planner.py    规划器提示词与工具（measure_text, submit_scene）
  data.py       样本读取（字段名别名可改）与流顺序
  pipeline.py   单个样本端到端 + 缓存与回放
  fonts/        固定字体 DejaVu Sans（含许可证）
scripts/
  demo_mock.py          离线端到端测试（不需要 API key）
  determinism_test.py   跨进程、不同哈希种子下的确定性测试
  run_baseline.py       在数据流上跑 B0 或 B0+ref
  selftest_b1.py        B1 离线自检（合成人类原图 + 模型替身）
  selftest_b23.py       B2/B3 离线自检（预设口味的评审与编辑器替身）
  b1_learn.py           B1 学习：分割 → 分组 → 判别 → 重建 → 验收 → 分剂量建库 + gallery
  b1_apply.py           B0 / B1（可加 B0+ref）在验证集上的首次生成 + 盲评页
  b1_judge.py           开发评审：成对比较与人类/生成判别
  train_b3.py           B3/B4 训练流（门槛 + 归因 + 学习，可续跑、可回滚）
  run_condition.py      任一条件在验证/测试集上运行（可加 --gate）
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

# 3) 用 Claude 跑 B0（设置 ANTHROPIC_API_KEY）
python scripts/run_baseline.py --data data/val.jsonl --out runs/b0 \
    --provider anthropic --model <模型ID> --seed 0

# 4) 用开源模型（vLLM / SGLang 等 OpenAI 兼容服务）
python scripts/run_baseline.py --data data/val.jsonl --out runs/b0_open \
    --provider openai --base-url http://localhost:8000/v1 --model <模型ID>

# B0+ref：用相同的验证集、模型和随机种子，参考图来自其他论文
python scripts/run_baseline.py --data data/val.jsonl --out runs/b0_ref \
    --provider anthropic --model <模型ID> --seed 0 --condition B0+ref --refs ref1.png ref2.png
```

`--refs` 和 `--planner-refs` 是同一选项，只在 `--condition B0+ref` 下可用；模型须支持图像输入。
参考图应从训练集或其他不参加评测的论文中固定选取，所有样本使用同一组。脚本拒绝验证集作者原图路径和字节相同的副本。
B0 和 B0+ref 使用不同的输出目录；`b1_apply.py` 同时生成多个条件时，将 B0+ref 的规划放在 `--plans` 下的 `with_refs/`。

规划缓存核对提示词和工具 schema 的哈希 `prompt_sha`、模型名、按顺序排列的参考图哈希，以及方法文本、图注和画布的哈希。
任一不匹配均重新规划，原因记在 `record.json` 的 `plan.cache_mismatch`；以前缺少这些字段的缓存也会失效。
按 Ctrl+C 中断的样本不会写入 `stream.jsonl`，可重跑重试。

规划器轮数上限由 `Config.planner_max_turns` 配置，`Config.loop_token_budget` 累计模型返回的输入和输出用量。
预算用完后不再请求下一轮；单次请求仍可能超出剩余预算。工具主动结束、模型停止调用工具和重复调用检测
也是停止条件。程序调用 `run_sample` 时可传入 `cancel=threading.Event()`，在请求和工具调用之间取消。

## 数据格式

每行一个 JSON，至少要有方法文本和图注。字段名不一致时改 `data.py` 里的 `FIELD_ALIASES`：

```json
{"id": "test_100", "method": "...", "caption": "...", "category": "Agent & Reasoning",
 "gt_image": "images/test_100.png", "aspect": 2.0}
```

评测样本的 `gt_image`（作者原图）**不传给规划器**；B1 只从训练集原图抽取经验，B0+ref 只看其他论文的图。
`aspect` 可选；给了就按它设定画布宽高比，所有方法（包括基线）要用同一种设置。

## 输出

`<out>/samples/<id>/` 下：

| 文件 | 内容 |
|---|---|
| `plan.json` | 缓存的规划结果 S⁰ 与规划器信息（提示词哈希、轮数、token） |
| `first.svg / first.png / first_ids.png / first_scene.json` | 首次生成的图（`_ids` 为诊断用的带 id 标签版本） |
| `planner_log.jsonl` | 每一轮的规划工具调用与 token |
| `record.json` | 检查结果、规划器显式配色计数、耗时 |

`<out>/stream.jsonl` 每行一个样本的 `record`，`run_config.json` 记录全部参数与流顺序。

### 共享默认样式

所有条件都可以为 `module`、`data`、`op` 选择 10 种内置形状：`rect`、`rounded`、`pill`、`ellipse`、
`cylinder`、`document`、`stack`、`hexagon`、`chevron`、`parallelogram`。生成规划不允许插图占位框。
渲染保留 `config.py` 中固定的角色填充色和描边色 `ROLE_PALETTE`，容器/连线/文字另有固定默认色；
默认色仅填补未指定的属性。`summary.json` 的 `planner_colors` 记录显式写了 `fill`、`stroke` 或 `text_color`
中任一项的元素数、全部规划元素数及两者的比例。在经验应用前统计，不计默认色、B1 覆盖的颜色或连线样式。

## 模块与条件

| 条件 | 组成 | 评测哪张图 | 主要脚本 |
|---|---|---|---|
| B0 | 规划 + 空经验库 | 首次生成 | `run_baseline.py` / `run_condition.py` |
| B0+ref | 规划时给其他论文的人类原图 | 首次生成 | `run_baseline.py --condition B0+ref` |
| B1 = B0 + M1 | 从人类原图学到的素材（+ 风格、约定） | 首次生成 | `b1_learn.py` → `b1_apply.py` |
| B2 = B0 + M3 | 评审–编辑循环 + 通过门槛（测试时评审看不到人类原图） | 循环后的图 | `run_condition.py --gate` |
| B3 = B0 + M2 | 训练集上带归因的跨样本学习，测试时冻结经验库 | 首次生成 | `train_b3.py` → `run_condition.py --library` |
| B4 = B1 + M2 + M3 | 从 B1 经验库开始训练，测试时再加门槛 | 循环后的图 | `train_b3.py --init-library` → `run_condition.py --gate` |

所有条件共用同一份规划缓存 `--plans`，所以差别只来自经验库和门槛。

## 经验是什么、怎么执行

经验库 `library.py` 的条目全是**数据**，由固定代码在规划之后确定性执行，从不进入规划器的上下文。
执行顺序：风格（只填规划器没指定的颜色）→ 约定（只在规划器没选形状时）→ 素材（按元素的概念）→ 规则。
每个被改动的属性都记下来源 `prov`，例如 `prov["visual"] = ["ast_003"]`、`prov["color"] = ["rul_012"]`。

| 种类 | 内容 | 从哪来 |
|---|---|---|
| `asset` 素材 | 矢量 glyph（`glyph.py`，带参数）或生图 prompt 模板（带 content/style 槽位）；概念、放置方式（独立图 figure / 框内图标 icon） | B1 |
| `style` / `convention` | 每篇论文实测的角色配色、风格形式；某类元素用什么形状 | B1 |
| `rule` 规则 | 条件（类型/角色/概念，或连线的标签概念）→ 一个 op（与编辑器同一套 op） | B3 归纳 |

**概念**（`concepts.py`）是把人类图和新规划连起来的钥匙：人类图里的元素由视觉模型从固定列表里标概念；
新规划的元素按标签文字确定性地打概念（例如 "Input images" → image，"Latent z" → tensor）。

**op 词表**（`ops.py`）由编辑器和规则共用：`set_color / emphasize / set_shape / use_asset / clear_asset /
set_edge_style` 与内容无关，可以归纳成规则；`set_label / set_bbox / set_parent / delete / merge / add` 只用于单篇编辑。

## B1（M1）：从人类原图学素材

```
人类原图 ─► 分割（SAM API；或本地 components 兜底）─► 掩码（像素级精确的框）
        ─► 分组（视觉模型看带编号掩码的图）─► 元素：类型 / 概念 / 角色 / 标签 / 放置 / 渲染方式
        ├─ 框（module/data/op）─► 实测填充色与线条色、风格形式、内置形状 ─► 风格、约定
        └─ 画出来的东西（visual）
              ─► 判别器：矢量 / 生图 / 先矢量后生图
              ─► 重建：glyph agent 写参数化矢量图；或 prompt agent 写带槽位的模板并生图（缓存）
              ─► 验收：确定性相似度（轮廓/颜色/结构/长宽比）且 独立评审模型 ≥ 4 分
              ─► 候选素材 ─► 跨论文按概念合并（支持数 = 论文数）─► 收录
```

**判别器怎么做**（`assets/route.py`）。三层，便宜的在前：
1. 像素统计（确定性）：颜色数、量化到 8 色后的误差、平缓渐变的比例等。扁平示意图颜色少、量化几乎无损；
   照片、显微图、渲染图、绘画式插图颜色多、量化误差大。用逻辑回归给出 p(生图)。
2. 分组模型给的渲染方式提示（flat / shaded / photo / plot）。
3. 结果本身：中间地带先试矢量，验收不过再生图。每次的结果都记下来，`b1_learn.py --fit-router`
   会用这些结果重新拟合逻辑回归——判别器从自己的尝试里学，不需要人工标注。
   默认权重只是先验，请在你的数据上至少重拟合一次。

**SAM 接口**（`assets/segment.py` 的 `SamApiSegmenter`）：`POST <url>`，JSON `{"image": base64 PNG}`，
返回 `{"masks": [{"bbox": [x,y,w,h], "segmentation": RLE 或 {"png": base64}, "score": ...}]}`。
这与 SAM 的 `SamAutomaticMaskGenerator`（`output_mode="uncompressed_rle"` 或 `"coco_rle"`）输出一致；
格式不同就改 `_request` / `_parse`。没有 SAM 时用 `--segmenter components`（扁平矢量图够用，复杂图请用 SAM）。

**生图接口**（`imagegen.py` 的 `HttpImageGen`）：OpenAI 兼容的 `/images/generations`。所有图按
（模型, prompt, 种子, 尺寸）缓存在 `--image-cache`，回放和反事实回放只读缓存。

```bash
# 离线自检（不需要 API）：合成 3 张人类图 + 预设答案的模型替身
python scripts/selftest_b1.py --out runs/selftest_b1          # 9 项全部 PASS 才继续

# 10 篇试点：分剂量建库（前 1/3/5/10 篇）
python scripts/b1_learn.py --data data/train.jsonl --out runs/b1 --n 10 --doses 1,3,5,10 \
    --segmenter sam_api --sam-url http://<host>/segment \
    --group-model anthropic:<视觉模型> --builder-model anthropic:<模型> \
    --judge-model openai:<另一家族模型> --image-model <生图模型> --fit-router
#    打开 runs/b1/gallery.html：每个素材和它来自的人类裁剪并排；每个元素走了哪条路、得分、是否收录

# 首次生成对比：B0 / B0+ref / B1 各剂量，共享规划缓存
python scripts/b1_apply.py --data data/val.jsonl --out runs/b1_eval --n 20 --plans runs/plans \
    --libs B1_n10=runs/b1/libs/b1_n10.json --provider anthropic --model <规划模型> \
    --image-cache runs/image_cache --image-model <生图模型>
```

模型参数统一写成 `provider:model[@base_url][#KEY_ENV]`，例如 `openai:Qwen2.5-VL-72B@http://localhost:8000/v1`。

## B2（M3）：单样本门禁 + 迭代改进

```
S = Φ(S⁰) ─► 渲染 ─► 评审（每条诊断带元素/连线 id、类别、严重度）─► 过门槛就停
                └─► 编辑器提 op（可用 list_assets 浏览素材库），每个 op 标明解决哪条诊断
                     ─► 按诊断分组：应用到副本 → 渲染 → 发出该诊断的评审多数投票复核
                     ─► 诊断消失才接纳这组 op，否则丢弃
```
门槛：多数评审给 pass，且没有 critical 诊断。被接纳的修改记录被改属性**修改前**的值和来源，
改过的属性来源记为 `edit:<n>`（不是经验条目）。训练时评审能看到本篇人类原图，测试时看不到。

```bash
python scripts/run_condition.py --name B2 --data data/val.jsonl --out runs/eval --plans runs/plans \
    --planner anthropic:<模型> --gate --critic anthropic:<模型> --critic openai:<模型> --editor anthropic:<模型>
```

## B3（M2）：跨样本学习与结构归因

每篇训练论文之后（`evolve/`）：
- **候选**：被接纳的修改所改属性在修改前的 `prov` 里的经验条目。
- **归因**：没有候选 → 不是经验造成的，进归纳池；一个 → 直接归因；多个 → **反事实回放**：
  按均值从低到高取至多 b 个，从缓存的 S⁰ 去掉该条目重新确定性生成，问发出诊断的评审该诊断是否还在；消失则归因于它。
- **记账**：Beta 统计。被归因 → beta+1；参与了首次生成但没被归因 → alpha+1；被学到的纠正规则覆盖了 → 也算一次 beta。
- **归纳**：可归纳的修改（与内容无关的 op）连同目标元素的特征进池；同一（特征模式, op）在 ≥k 篇出现成为候选规则；
  在所有已见论文的缓存规划上**确定性回放**算精度（命中的元素中，确实被这样改过的比例），覆盖 ≥k 篇且精度达标才收录，取能通过的最一般的模式。
- **淘汰**：观测足够后，均值上界低于阈值的条目退役（保留在文件里，不再执行）。
- **快照与回滚**：每篇之后存 `libs/step_XXXX.json`；可选每 N 篇在验证集上评分，比最好成绩低太多就回滚。

```bash
# 离线自检：预设口味的评审和编辑器替身；预埋一个坏规则、一个坏素材
python scripts/selftest_b23.py --out runs/selftest_b23        # 12 项全部 PASS 才继续

# B3：从空库训练；B4：--init-library runs/b1/libs/b1_n10.json
python scripts/train_b3.py --data data/train.jsonl --out runs/b3 --plans runs/plans \
    --planner anthropic:<模型> --critic anthropic:<模型> --critic openai:<模型> --editor anthropic:<模型> \
    --val data/val.jsonl --val-n 10 --val-every 20 --dev-critic openai:<模型>

# 测试：冻结经验库，只看首次生成
python scripts/run_condition.py --name B3 --data data/test.jsonl --out runs/test --plans runs/plans \
    --planner anthropic:<模型> --library runs/b3/library_final.json
```

自检里能看到的现象（也是论文里要展示的）：坏规则和风格共同写了 loss 的颜色，反事实回放只归因坏规则、放过风格；
坏素材被直接归因后退役；学到“自己的模块要强调”“采样连线用虚线”“输入图像用图块素材”“loss 颜色纠正”四条规则；
留出论文的首次生成问题数从 9 降到 0；不同哈希种子下学到的库逐字节相同。

## 固定与可进化的边界

只有经验库（`library.py` 中的 Entry）可以进化，其余全部固定：

| 组件 | 实现位置 | 状态 |
|---|---|---|
| 主循环、停止条件、重复调用检测 | `loop.py` | 固定 |
| 上下文：提示词、论文文本截断、B0+ref 的参考图缩放 | `planner.py` `data.py` | 固定 |
| 工具与参数校验 | `planner.py` `loop.py` | 固定 |
| 执行环境：固定字体、确定性实现与渲染 | `fonts/` `realize.py` `render.py` | 固定 |
| 缓存、回放、日志、token 统计 | `pipeline.py` | 固定 |
| 经验（素材、风格、约定、规则） | `library.py` | **唯一可进化部分（B0 为空）** |
| 素材学习流程（分割、分组、判别、重建、验收） | `assets/` | 固定（模型只做分组、重建、评审；验收和合并是确定性的） |
| 评审、编辑器、门槛 | `gate/` | 固定 |
| 归因、记账、归纳、淘汰 | `evolve/` | 固定 |

**经验不进入规划器的上下文。** 它由 `ExperienceLibrary.apply` 在规划之后执行。
训练时的编辑器可以浏览素材库（它产生修改信号，本身不被评测）；评审和编辑器都看不到 `prov`。
B0+ref 直接传入其他论文的参考图，但不应用任何经验；规划日志记录 `prompt_sha` 和参考图哈希。

## 还没做的部分

- 真实模型、真实 SAM 和生图服务的端到端运行（离线自检只验证了流程和机制）。
- 布局模板类经验（整体结构的复用）；目前规则只作用于单个元素或连线。
- 留出评审的最终评测脚本（PaperBananaBench 对比协议 + AI/人类可分辨度）；开发用的 `b1_judge.py` 可先用。
- 路由不做全局避障：连线穿过元素会被 `checks.py` 报告，但不会被自动修正；作为独立图（figure）放置的素材没有外框，连线从元素框边缘出发。
- SVG 文字使用 DejaVu Sans；在没装这个字体的机器上查看 SVG 可能有细微差别，
  需要时把 `Config.embed_font_in_svg` 设为 True（文件会大约 700 KB）。
