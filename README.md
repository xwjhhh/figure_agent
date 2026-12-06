# figure_agent：首次生成基线与 B1 经验库

所有条件都只评测首次生成，不调用编辑器。

| 条件 | 规划输入 | 规划后的经验库 |
|---|---|---|
| B0 | 方法文本和图注 | 空 |
| B0+ref | 方法文本、图注和其他论文的人类原图 | 空 |
| B1 | 与 B0 相同，并共享 B0 的初始规划 | 从训练集人类原图抽取的形状、约定和配色 |

## 流程

```
论文方法文本 + 图注
   │
   ▼  规划器 P（LLM）——配置与输入相同才复用 plan.json
场景图 S⁰（模型设计的坐标；连线只存关系）
   │
   ▼  Φ：应用经验（确定性，规划之后）——B0 和 B0+ref 的经验库为空
场景图 S + 溯源 prov
   │
   ▼  实现（确定性）：L 局部重排 → H 几何卫生 → 文字排版 → 连线路由
   ▼  渲染：同一份绘制清单同时输出 SVG 和 PNG
首次生成的图（first.*）——评测的就是它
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
  library.py    经验库：风格 / 形状 / 约定条目，apply() 在规划后确定性执行并写 prov
  extract/      B1 抽取：inventory（视觉模型清点）、verify（形状验收）、colors（测色）、
                tfidf（风格选择）、run（单篇抽取与缓存）、aggregate（建库与去重）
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
  b1_selftest.py        B1 离线自检（合成人类原图 + 脚本化视觉模型）
  b1_learn.py           B1 学习：抽取 + 分剂量建库 + gallery
  b1_apply.py           B0 / B1（可加 B0+ref）在验证集上的首次生成 + 盲评页
  b1_judge.py           开发评审：成对比较与人类/生成判别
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

## B1：从人类原图学习图元与风格（不用编辑信号）

B1 只回答一个问题：**把训练集人类原图里的形状和配色学成经验、在规划之后确定性地执行，首次生成的图会不会变好？**
它不用评审、不做生成后的迭代修改，也不做跨样本归因（那是 B2/B3）。B0 和 B1 共享同一份规划 S⁰，
因此两者的差别来自经验库。与 B0+ref 比较则检验抽取经验是否比直接给规划器看示例更有效。

### 每篇训练论文抽取什么（`figevo/extract/`）

| 步骤 | 做法 | 谁来做 |
|---|---|---|
| 清点 | 视觉模型看人类原图（≤1568 px），提交：叶子元素（bbox、类型、角色、形状引用）、新形状的路径（单位框内 `M L H V C Q Z`）及其示例框、风格形式（填充方式/圆角/线宽/组框/强调方式，均为枚举）、无法表达的结构 | 模型，结果缓存为 `inventory.json` |
| 形状验收 | 在示例框的裁剪上比较轮廓：IoU + 边界 F + 最差边带 IoU（满分 3）。只有比**所有**内置形状都高出 `margin` 才算新形状；否则映射到最接近的内置形状，或拒绝 | 确定性 |
| 颜色测量 | 对每个 module/data/op 框，在**原分辨率**上测：填充色 = 内部区域的主色；线条色 = 边缘细环内、离填充色和背景都最远的像素的主色（填充与背景之间的抗锯齿混合视为无边框）| 确定性 |
| 角色配色 | 每个角色（input/model/ours/loss/output…）取该角色框的测量色 swatch；主色（填充和线条中更饱和的那个）按 ΔE 分组成调色板 | 确定性 |

### 怎么聚合成经验库（`figevo/extract/aggregate.py`）

- **风格 `sty_###`**：每篇论文一个（调色板 + 角色 swatch + 风格形式）。如果库里已有风格的形式完全相同、
  调色板距离（面积加权的对称 chamfer ΔE）< `style_merge_de`（默认 15），就不新建，只把这篇论文加到它的来源里。
  新论文用风格时，取方法文本 TF-IDF 最相近、优先同领域的训练论文的风格。
- **形状 `shp_###`**：各论文的新形状按轮廓相似度合并，来自至少 `k` 篇论文才收录。
- **约定 `conv_<type>_<role>`**：某类元素（如 data/input）用什么形状，至少 `k` 篇论文支持才收录。
- 每个被经验改动的属性都写进 `prov`（如 `color ← sty_001#palette`，`shape ← conv_data_input`），供 B3 归因。

### 运行

```bash
# 0) 离线自检（不需要 API、不需要数据）：合成 6 篇“人类原图”+ 脚本化的视觉模型，
#    检查风格去重、梯形被学成新形状、错误形状被拒、约定、swatch 复制、prov 记录
python scripts/b1_selftest.py --out runs/b1_selftest      # 全部 PASS 才继续

# 1) 学习：训练集按领域轮流抽 10 篇；分别用前 1/3/5/10 篇建库（k=2）
python scripts/b1_learn.py --data data/train.jsonl --out runs/b1 --n 10 --doses 1,3,5,10 --k 2 \
    --provider anthropic --model <视觉模型>
#    打开 runs/b1/gallery.html 逐条核对：形状渲染 vs 原图裁剪、每个风格的色块、被拒的形状

# 2) 同场生成 B0、B0+ref 和各剂量的 B1；不传 --refs 则省略 B0+ref
python scripts/b1_apply.py --data data/val.jsonl --out runs/b1_eval --n 20 --plans runs/plans \
    --libs B1_n1=runs/b1/libs/b1_n1.json B1_n10=runs/b1/libs/b1_n10.json \
    --provider anthropic --model <规划模型> --refs ref1.png ref2.png
#    compare.html 为盲评页（字母顺序随机，key.json 是答案），annotation.csv 是 D1–D7 缺陷标注表

# 3) 开发评审（用与规划器不同的模型家族）：成对比较（两种呈现顺序一致才算胜）+ 人类/生成判别
python scripts/b1_judge.py --data data/val.jsonl --run runs/b1_eval --pairs B0:B1_n10 B0+ref:B1_n10 \
    --disc B0 B1_n10 --provider openai --model <评审模型>
```

视觉模型的清点结果和规划结果都有缓存。更换清点模型时请使用新的抽取 `--out`；规划缓存按上述规则自动失效。

### 预期与判读

| 缺陷 | B1 预期 | 看哪里 |
|---|---|---|
| D1 图元单调（全是圆角矩形） | 变好：data 用圆柱/文档、输出用胶囊等 | gallery 的约定表；compare 页 |
| D2 配色通用、没有强调色 | 变好：用人类论文的成套配色，ours 有强调色 | gallery 的风格表 |
| D3–D7 布局、内容取舍、层次、几何、字号 | **不应变化**（B1 不碰规划） | 若变化说明有泄漏，需排查 |

剂量从 1 到 10 时，D1/D2 应单调改善或持平；如果 n=1 已经和 n=10 一样好，说明学到的主要是“有一套像样的配色”，
不是“多篇论文的共识”，这也是值得写进论文的结论。

### 已知限制

- 线条色在 JPEG（4:2:0 色度下采样）或被大幅缩小的图上会偏浅，填充色不受影响。PaperBananaBench 原图如果是 JPEG，
  可以从论文 PDF 以 300 dpi 重新栅格化主图后再抽取。
- `visual`（插图）不测颜色、不学形状；它们留给后面的插图配方经验。
- 风格选择目前只用“最相近训练论文”，没有学“哪种风格适合哪类图”。

## 固定与可进化的边界

只有经验库（`library.py` 中的 Entry）可以进化，其余全部固定：

| 组件 | 实现位置 | 状态 |
|---|---|---|
| 主循环、停止条件、重复调用检测 | `loop.py` | 固定 |
| 上下文：提示词、论文文本截断、B0+ref 的参考图缩放 | `planner.py` `data.py` | 固定 |
| 工具与参数校验 | `planner.py` `loop.py` | 固定 |
| 执行环境：固定字体、确定性实现与渲染 | `fonts/` `realize.py` `render.py` | 固定 |
| 缓存、回放、日志、token 统计 | `pipeline.py` | 固定 |
| 经验（风格、形状、约定；以后是改写规则、布局模板、插图配方） | `library.py` | **唯一可进化部分（B0 为空）** |
| 从人类原图抽取经验（B1） | `extract/` | 固定（视觉模型只做清点，验收与测色是确定性的） |

**B1 经验不进入模型上下文。** 它由 `ExperienceLibrary.apply` 在规划之后执行。
B0+ref 直接传入其他论文的参考图，但不应用任何经验；规划日志记录 `prompt_sha` 和参考图哈希。

## 还没做的部分

- 训练集上的两个评审 agent：对照**本篇**人类原图找设计差距；指出“像 AI 画的”地方。
- B2（单样本门禁 + 迭代改进）和 B3（跨样本学习、反事实回放归因）。
- 改写规则、布局模板、插图配方三类经验的执行器。
- 留出评审的评测脚本（PaperBananaBench 对比协议 + AI/人类可分辨度）。
- 规划器暂不支持插图生成；渲染器仍可读取带 `visual.asset_path` 的已有场景。
- 路由不做全局避障：连线穿过元素会被 `checks.py` 报告，但不会被自动修正。
- SVG 文字使用 DejaVu Sans；在没装这个字体的机器上查看 SVG 可能有细微差别，
  需要时把 `Config.embed_font_in_svg` 设为 True（文件会大约 700 KB）。
