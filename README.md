<div align="center">
  <img src="assets/logo.svg" alt="Latent Lab Logo" width="760" />

  <p style="margin-top: 12px;">
    <a href="https://github.com/orange11-forever/Latent-Lab/actions/workflows/ci.yml">
      <img src="https://github.com/orange11-forever/Latent-Lab/actions/workflows/ci.yml/badge.svg" alt="CI" />
    </a>
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-2.x_CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Ollama-Local_LLM-4C9AFF" alt="Ollama" />
    <img src="https://img.shields.io/badge/FastAPI-Local_Server-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/React_18-TypeScript-61DAFB?logo=react&logoColor=0d1117" alt="React + TypeScript" />
    <img src="https://img.shields.io/badge/ECharts-5.x-AA344D?logo=apacheecharts&logoColor=white" alt="ECharts" />
    <img src="https://img.shields.io/badge/Desktop-WebView2-2563EB" alt="pywebview" />
  </p>

  <p>
    <b>提出一个关于模型的问题 → 只改一个条件 → 跑一次实验 → 看实测数据有没有支持你的猜想。</b>
  </p>
</div>

---

## 为什么要做 Latent Lab

平时在本地跑模型或做小型训练时，常常遇到这些问题：

- 用 **Ollama** 跑一个小模型，只能看到它最后回答了什么，很难直观看出这次生成花了多久、慢在加载还是处理输入还是生成输出。
- 用 **PyTorch** 做训练，终端里能打印损失和梯度，但几串滚动的数字很难让人看清参数和各层梯度是怎么一步步变化的，也很难看出从哪一步开始震荡。
- 过几天回头看实验，只剩下一张截图，却忘了当时用的是哪个模型版本、什么输入、什么超参数和随机种子。
- 想把两次实验摆在一起对比时，很难快速确认两次之间是不是只改了一个变量、有没有混进冷启动等环境干扰。

**Latent Lab** 把这些信息放进同一个本地工作台：打开软件先看全局仪表盘（当前模型、运行状态、实时曲线和最近实验），需要深究时再点进某一次运行、某一层或某个快照，并把多次实验并排对照。

---

## 实验结果如何核对

- **按实际执行条件对照。** 探针分别记录请求与生效的精度、设备、分词输入摘要、截断和权重来源。字符快照固定使用 FP32。CPU 上的 HF 探针使用 FP32，扫参会过滤不可选的精度。旧记录缺少精度或权重证据时，页面会提示无法核实。
- **新训练使用独立验证窗口。** 内置古诗文按篇目分组，算术语料按完整行分组。自定义文本继续按字符位置 90% / 10% 划分。默认验证种子为 20053，每次至多取 128 个不同窗口，起点和指纹随配置保存。更改训练批大小不改变验证样本。旧版克隆和扫参继续沿用原有拆分、采样与验证方式。
- **区分全程统计和曲线采样。** 新训练逐步记录训练损失和裁剪前梯度范数，即使降低曲线采样频率，也能重算峰值与对应步数。旧实验的峰值仅代表已记录点。缺失验证损失时不会拿训练损失替代。
- **结论草稿保存在当前窗口。** 自动刷新、切换问题和切换视图会保留编辑内容，关闭窗口或手动刷新前请点击“保存结论”。

## 观察什么

### 1. 推理时，模型跑得怎么样（多后端 · `v0.3`）
- 连接本机 Ollama，自动读取本地模型列表（如 `qwen3:4b`、`qwen3.5`），流式显示生成过程（支持分离展示 `thinking` 与 `response` 通道）。
- 将耗时拆成 **模型加载（`load`）｜处理输入（`prompt_eval`）｜生成输出（`eval`）** 三段，支持多次运行堆叠条形图对照。
- 严格区分 **Ollama 服务端原生报告** 与 **工作台客户端测得**（如首分块延迟 TTFT、流式分块到达速率）。
- 切换到 **OpenAI 兼容服务**后，通过模型列表和 Chat Completions 流采集生成文本、客户端计时，以及服务实际报告的 token 用量。运行配置冻结协议、服务地址和采样参数。
- 同一配置可连续测量 1–20 轮。Ollama 支持在首轮前预加载模型。详情页可逐轮查看文本与耗时，并按指标查看有效样本数、中位数、均值、总体标准差和范围。预热、失败或取消的轮次均排除在统计之外。

### 2. 训练时，模型是怎么一点点变的（PyTorch 训练与演化回放 · `v0.3`）
- 在独立子进程中运行字符级 Transformer 训练任务（内置古诗文选集、算术与等差数列语料，也支持粘贴自定义文本）。
- 实时采集并绘制：
  - **训练损失与验证损失曲线**
  - **裁剪前总梯度 L2 范数曲线**（对数坐标）
  - **各层梯度范数热力图**（`embed` → `L0.attn / L0.mlp` → … → `head`）
  - **参数变化曲线**：区间更新量 $\|\Delta\theta\|_2$ 与距初始权重距离 $\|\theta_t - \theta_0\|_2$
  - **关键步骤快照**（`init` / `best` / `diverged` / `final`）及各层权重分布统计、生成文本演变。
  - **训练演化回放**。在同一次训练中选取两个已保留的步骤，查看每组真实参数的差值 L2 范数。在同一段冻结输入、同一层和同一头上并排查看因果注意力与差值，也可固定基准逐帧播放。
  - **实际学习率曲线**。固定、线性衰减、余弦衰减三种调度均从指定学习率开始。线性与余弦在多步训练的最后一次更新降到零，单步训练使用初始学习率。
  - 新实验在每个语料拆分的全部合法窗口中采样。克隆 v0.2 训练会沿用旧版窗口采样规则，以保留同种子的抽样顺序。

### 3. 推理时，模型内部发生了哪些可测量的变化（PyTorch 推理探针 · `v0.2 已支持`）
- 支持三种权重来源：**本机 HuggingFace 权重文件夹**、**按模型名拉取（可配置 HF 镜像源如 `hf-mirror.com`）**，以及**工作台自训练产出的模型快照**。
- 在独立子进程中以 `eager attention` + `forward hook` 采集逐层激活统计（`L2 范数`、`标准差`、`最大绝对值尖峰`、`稀疏度`）与全序列因果注意力张量 `[layer, head, query, key]`。
- 支持点击任意 token 进行下钻（查看它对前文各位置的权重分配、各头归一化注意力熵、跨层隐藏状态范数及逐步生成的 Top-K 候选概率），并支持多次探针运行的层激活单变量对照。
- **明确解释边界**：界面固定提示——热力图展示的是权重数值分布，既不代表 Ollama 同名模型的内部状态，也不能单凭它断言模型为什么给出某个答案。

### 4. 只改一个条件扫过一组参数，并把实验完整打包带走（批量扫参与实验包归档 · `v0.4`）
- **单变量批量串行扫参**：选定任意一次推理、探针或训练运行作为基准，沿用基准配置，让一个目标参数（如学习率 `lr`、梯度裁剪阈值、采样温度 `temperature` 等）依次取 2–12 组候选值**串行运行**。手动任务与扫参共用一条工作区队列。完成的候选会逐个与基准核对，标出额外变化和缺失证据。
- **参数敏感度汇总与稳定边界**：实时汇总绘制「参数值 → 主/次核心指标」双轴敏感度曲线，区分成功、取消和失败的候选，并支持一键将全部扫参运行送入对照视图叠放曲线。
- **Markdown 研究报告与离线自包含实验包（`.zip`）**：支持一键预览、复制或下载结构化 `.md` 研究报告，以及导出包含问题、运行配置、事件流、可选权重/探针产物与 `SHA-256` 校验清单的自包含 `.zip` 实验包；导入时自动校验哈希与安全张量格式，遇编号冲突自动重映射并保留原始出处映射。

---

## 核心设计原则

1. **以「问题」为中心，而非堆砌图表**  
   顶层对象是研究问题（包含猜想、准备改变的控制变量、关联运行与最终结论）。支持一键「基于某次运行克隆配置，只改一个条件再跑一次」。
2. **按实际后端和任务保留数据出处**
   运行来源为 `ollama`、`openai_compatible` 或 `pytorch`。同名模型可以由不同服务提供。对照视图核对任务类型、后端及已记录的服务地址，仅对来源一致的记录叠图。注意力与激活属于实际执行前向计算的那次 PyTorch 实验。
3. **每张图都标明出处，采不到就留空**  
   每张卡片底部固定展示数据来源、模型版本摘要（如 Ollama `digest`）、语料 `SHA-256`、运行编号与随机种子。Ollama 不提供的内部张量（注意力、层激活）直接留空并注明原因。
4. **自动核验单变量对照**  
   对照视图核对参与运行的业务参数和实际执行条件，单独提示冷/热启动、设备、验证窗口或曲线记录间隔的差异。
5. **运行与查看隔离，保留已落盘数据**
   训练任务在独立子进程中执行，边跑边按行追加写入本地文件。即使训练中途出现 `NaN` 发散或异常中断，仪表盘仍能正常打开并对比中断前已采集的全部数据。

---

## 技术栈

项目仅使用 **Python + TypeScript** 两种语言，围绕「必须能跑 PyTorch 探针、图表能交互下钻、训练崩溃不拖垮界面」三项核心要求选型：

| 层级 | 技术选型 | 在项目中的职责 |
|---|---|---|
| **桌面窗口外壳** | **pywebview**（基于 Windows 原生 Edge WebView2） | 提供轻量原生桌面窗口，省去重型 C++/Qt 编译链，也可随时切回浏览器打开 |
| **前端工作台** | **React 18 + TypeScript 5 + Vite 5** | 仪表盘、问题管理、运行详情下钻、单变量配置差异核对与实时状态轮询 |
| **可视化图表** | **Apache ECharts 5** | 绘制三阶段推理耗时堆叠条形图、流式到达速率曲线、多实验叠加损失曲线、对数坐标梯度曲线与分层梯度热力图 |
| **本地服务与通信** | **FastAPI + Uvicorn + httpx** | 通过适配器发现模型、采集 NDJSON / SSE 流，调度训练子进程，提供增量事件与快照查询 |
| **模型与实验引擎** | **PyTorch 2.x（CUDA / CPU）**、**Ollama 原生接口**、**OpenAI 兼容接口** | 外部推理服务负责生成与原生用量报告。PyTorch 执行训练、探针与快照回放 |
| **数据存储** | **自包含运行目录（JSON / JSONL / `.pt`）+ SQLite 3** | 目录是唯一事实来源（`spec.json` 只读冻结、`events.jsonl` 追加落盘）；SQLite 仅作问题与运行的轻量检索索引，损坏可随时从目录重建 |
| **自动化测试** | **Pytest + FastAPI TestClient** | 覆盖单变量核验、同种子确定性复现、训练中途崩溃恢复、跨源防混校验及删库重开测试 |

---

## 架构与存储结构

```mermaid
flowchart LR
    subgraph A["外部推理观察"]
        O1["Ollama NDJSON 适配器"] --> O2["统一运行器 · 预热与分轮测量"]
        C1["OpenAI 兼容 SSE 适配器"] --> O2
    end
    subgraph B["链路 B：PyTorch 实验子进程"]
        P1["字符级 Transformer 训练器<br/>（独立子进程隔离运行）"] --> P2["分层梯度 / 参数距离 / 快照采集"]
        P3["PyTorch 推理内部探针<br/>（本地目录 / HF 镜像 / 训练快照）"] --> P4["逐层激活统计 + 因果注意力矩阵"]
    end
    O2 --> D[("data/runs/run-xxxx/<br/>spec.json + events.jsonl + artifacts/")]
    P2 --> D
    P4 --> D
    D --> IDX[("latentlab.db<br/>SQLite 轻量索引（可从目录重建）")]
    D --> API["FastAPI 本地服务"]
    D --> R["固定输入 · 权重与注意力回放"] --> API
    IDX --> API
    API --> UI["React + TypeScript + ECharts<br/>WebView2 桌面窗口 / 本地浏览器"]
```

**运行目录保留实验原始记录。** SQLite 保存检索索引与版本化摘要。已完成的运行首次读取时生成摘要，后续列表请求复用摘要。配置、状态或事件文件变化后会重新计算。关闭所有实例后可从目录重建索引。问题、扫参和父训练可能位于其他目录，迁移整个工作区时请备份完整的 `data/`。

同一数据目录的调度者在任务活动期间持有系统文件锁。其他实例仍可查看记录，提交或取消冲突任务会收到 HTTP 409。恢复时先核实子进程是否仍存活。长时间没有模型事件会标记进度延迟，加载中的任务可手动取消。

```text
Latent-Lab/
├── latentlab/
│   ├── __main__.py        # 桌面窗口（pywebview）与本地服务启动入口
│   ├── server.py          # FastAPI 路由与实时事件轮询 / SSE 流
│   ├── store.py           # 运行目录读写、配置冻结、心跳检测与索引重建
│   ├── workspace.py       # 工作区互斥与整包导入日志恢复
│   ├── scheduler.py       # 手动运行、批量扫参与跨实例所有权
│   ├── jobs.py            # PyTorch 训练与探针的进程管理
│   ├── experiments.py     # 新旧配置迁移、冻结验证窗口、训练汇总
│   ├── inference.py       # 后端注册、冻结配置、重复测量与取消
│   ├── ollama.py          # Ollama 原生 NDJSON、预加载与分段耗时
│   ├── openai_compatible.py # OpenAI 兼容的模型发现与 Chat Completions SSE
│   ├── replay.py          # 训练快照索引、逐层权重与固定输入的注意力差异
│   ├── probe.py           # PyTorch 独立推理探针（层激活、注意力矩阵与切片查询）
│   ├── probe_tensors.py   # 分层写入、按需映射读取与旧 NPZ 兼容
│   ├── trainer.py         # PyTorch 独立训练子进程与分层梯度/快照探针
│   ├── corpus.py          # 内置训练语料与 SHA-256 校验
│   ├── compare.py         # 单变量对照核验与跨链路防混规则
│   ├── sweep.py           # 单变量批量串行扫参调度与参数敏感度指标汇总
│   ├── reports.py         # 完整 Markdown 报告与分享版指标摘要
│   └── archive.py         # 离线 .zip 实验包校验、关联映射与导入/导出
├── frontend/              # React 18 + TypeScript + Vite + ECharts 前端源码
├── packaging/             # PyInstaller 独立可执行程序规范与 build_windows.ps1 打包脚本
├── tests/                 # 端到端自动化测试（单变量对照、扫参、归档校验、崩溃恢复、删库重开）
├── prototype/             # 早期静态交互原型稿
├── start_latent_lab.bat   # Windows 一键启动脚本
└── data/                  # 本地运行数据目录（自动生成，已加入 .gitignore）
    ├── questions/q-xxxx.json
    ├── sweeps/sweep-xxxx.json
    ├── runs/run-xxxx/
    │   ├── spec.json      # 创建时冻结为只读的完整实验配置与环境信息
    │   ├── meta.json      # 所属问题、标签与备注
    │   ├── status.json    # 运行状态与起止时间
    │   ├── events.jsonl   # 追加写入的逐步/逐分块事件流
    │   └── artifacts/     # snap_*.pt 关键快照与 checkpoints/step-*.pt 回放权重
    └── latentlab.db
```

---

## 快速开始

### 环境要求
- **操作系统**：Windows 10 / 11（自带 Edge WebView2 运行时即可打开原生桌面窗口）
- **Python**：3.11+
- **Node.js** 20 及以上，推荐使用与 CI 一致的 22（构建前端和运行浏览器测试时需要）
- **可选**：[Ollama](https://ollama.com/)（用于推理耗时观察，如 `ollama pull qwen3:4b`）、NVIDIA GPU（用于加速 PyTorch 训练，无 GPU 时自动回退至 CPU）

### 1. 克隆仓库并安装依赖

```powershell
git clone https://github.com/orange11-forever/Latent-Lab.git
cd Latent-Lab

# 创建虚拟环境并安装基础依赖（含 FastAPI / Transformers / Safetensors 等）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 安装 PyTorch（NVIDIA CUDA 12.8 示例；若仅使用 CPU 可去掉 --index-url 参数）
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 2. 构建前端界面

```powershell
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
```

构建产物会输出到 `latentlab/web/`，由本地服务直接托管。

### 3. 启动 Latent Lab

双击根目录下的 **`start_latent_lab.bat`**，或在终端中运行：

```powershell
# 方式一：打开原生桌面窗口（默认）
.\.venv\Scripts\python.exe -m latentlab

# 方式二：在系统默认浏览器中打开
.\.venv\Scripts\python.exe -m latentlab --browser

# 方式三：仅启动后台 HTTP 服务（默认端口 8765）
.\.venv\Scripts\python.exe -m latentlab --server --port 8765
```

---

## 上手跑两个真实实验

1. **实验 A（Ollama 推理耗时对照）：短文 vs 长文，时间花在哪？**
   - 点击右上角 `＋ 新问题`，选择内置的「短文 vs 长文耗时」模板创建问题。
   - 在「新运行」中选择「外部推理测量」、Ollama 和本机模型（如 `qwen3:4b`），填入短文示例。勾选预热并设为 3 轮测量。
   - 打开刚跑完的记录，点击右上角 **「改一个条件重跑」**，只把提示词换成「长文示例」再跑一次。
   - 进入左侧 **「⏱ 推理耗时对照」**，即可看到单变量核验结果与三阶段堆叠耗时对比。

2. **实验 B（PyTorch 训练曲线对照）：学习率翻 10 倍会更快收敛还是开始震荡？**
   - 新建问题后，点击 `▶ 新运行` → 选择 `PyTorch 小型训练实验`，固定 `seed=42`，先跑一次 `lr=1e-3`。
   - 完成后点击 **「改一个条件重跑」**，只将学习率分别改为 `1e-2` 和 `3e-2` 各跑一次。
   - 进入左侧 **「📉 训练曲线对照」**，在同一坐标系下叠加查看损失下降速度、震荡区间、对数梯度范数峰值与各层梯度热力图，并在问题页记下你的实验结论。
   - 在任一训练详情打开「训练演化回放」，固定第 0 步作基准，切换目标快照与注意力头。固定输入取训练语料开头至多 24 个字符，同时受模型上下文长度限制。每次新训练最多保留 12 个常规中间验证点，以及初始、最终、最佳和发散的关键权重。旧实验只回放仍有权重文件的步骤。

### 访问本地服务

桌面窗口和浏览器均使用同源 API。前端在写入前通过 `GET /api/session` 获取本次启动的会话令牌，随 `X-LatentLab-Session` 请求头发送。没有浏览器来源标记的本机脚本仍可使用 HTTP 接口。默认不开放跨源访问。开发时优先运行 `npm.cmd run dev` 并使用 Vite 的同源代理，确需跨源时可将允许的回环来源以逗号分隔写入 `LATENTLAB_DEV_ORIGINS`。不要把工作台代理到公网。

`GET /api/health` 可快速检查服务就绪状态，无需等待外部推理服务。运行和扫参列表均支持 `limit`（1–1000）和 `offset`。实时详情可用 `/api/runs/{rid}/events?offset=...` 增量读取。

### 接入另一个推理服务

在「新运行」的推理后端中选择「OpenAI 兼容服务」，输入运行中的服务地址并连接，然后从返回的模型列表中选择模型。地址随本地设置保存。例如，LM Studio 使用端口 1234 时可填写 `http://127.0.0.1:1234/v1`，本机 Ollama 的兼容入口通常为 `http://127.0.0.1:11434/v1`。[LM Studio 接口文档](https://lmstudio.ai/docs/developer/openai-compat) · [Ollama 兼容接口文档](https://docs.ollama.com/api/openai-compatibility)

首次启动可用 `OLLAMA_HOST_URL` 或 `LATENTLAB_OPENAI_BASE_URL` 指定服务地址。需要鉴权的兼容服务可同时设置进程环境变量 `LATENTLAB_OPENAI_API_KEY`，凭据仅随请求发往启动时配置的源。配置密钥后，请通过本机桌面窗口或回环地址打开工作台。旧版 `POST /api/runs/ollama` 入口继续可用。

### 批量单变量扫参、实验包归档与独立打包（`v0.4`）

1. **批量单变量扫参**：在任一运行详情页点击 `⇄ 单变量扫参`（或在左侧进入 `⇄ 批量扫参`），选择唯一要改变的参数并填入 2–12 组候选值。后台队列会严格串行跑完各组候选，实时更新 `参数值 → 核心指标` 敏感度汇总图，并支持一键进入对照视图叠放全部曲线。
2. **分享和备份。** “问题与实验”提供精简分享报告与完整报告。精简版移除题目、提示词、笔记、模型名、路径和冻结配置，仍包含运行编号与指标。完整 ZIP 可能含自定义语料、原始输入、生成结果、日志和关联扫参基准信息。取消附带权重只会去除 `artifacts/`，请先核对内容再分享。
3. **导入与恢复。** 问题包保留所属扫参与运行，编号冲突时会更新本地关联。单次运行单独导入时默认不归类。只有原始权重、父训练和依赖均可用时才能直接重跑。导入中断后会在重开工作区时回滚未提交的批次。导入和导出的上限为 512 MiB 压缩包、1 GiB 展开数据、500 项和单条 JSON 16 MiB。超限时可按运行分别导出。哈希用于一致性核验，请单独确认来源。
4. **探针存储。** 新注意力张量按层写入 `.npy` 文件，按头与 token 映射读取，另存每个位置的统计值。旧版 `.npz` 仍可查看，读取时需要解压相关数组。采集前的内存估算只覆盖要保存的张量，模型参数、临时计算和运行时仍会占用额外资源。

### Windows 便携版

GitHub 发布流程构建 CPU 便携版。解压后保留 `_internal` 并运行 `LatentLab.exe`。便携包附带[运行说明](packaging/PORTABLE.md)。需要 CUDA 时可按前面的源码安装方式使用支持显卡的 PyTorch。

开发者可在 Windows x64、Python 3.13 的独立环境中复用验证过的依赖版本。以下命令从仓库根目录运行。

```powershell
python -m venv .venv-portable
$py = ".\.venv-portable\Scripts\python.exe"
$c = "packaging\constraints-windows-cpu.txt"
& $py -m pip install --no-deps torch --index-url https://download.pytorch.org/whl/cpu -c $c
& $py -m pip install torch -r requirements.txt pyinstaller -c $c
& $py -m pip check
powershell -ExecutionPolicy Bypass -File .\packaging\build_windows.ps1 -Python $py
```

脚本生成 `dist\LatentLab-Windows-x64.zip` 前会启动打包后的程序，在临时工作区完成训练、探针和重开回放。Windows CUDA 12.8 开发环境的版本记录见 [cu128 约束文件](packaging/constraints-windows-cu128.txt)。复用该文件请将上例的 CPU 索引切换为 `https://download.pytorch.org/whl/cu128` 并更换约束文件。

---

## 运行自动化测试

套件使用本地协议夹具测试 NDJSON / SSE 的预热、重复、取消与异常流，并运行真实的小型 PyTorch 训练和探针。回放用例核对分组权重差、指定头的注意力、逐步学习率，以及旧最佳快照被覆盖后的行为。测试还覆盖单变量对照、单变量串行扫参、离线 `.zip` 实验包篡改拦截与编号重映射、训练中断和 SQLite 索引重建。

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.pytest_tmp -v
cd frontend
npm.cmd run build
npx.cmd playwright install chromium
npm.cmd run test:browser
cd ..
.\.venv\Scripts\python.exe packaging/smoke_windows.py
```

---

## 路线图

- [x] **v0.1**：Ollama 流式推理统计与三段耗时对照、PyTorch 独立子进程训练（损失 / 分层梯度 / 参数距离 / 权重快照）、问题-猜想-单变量核验-结论闭环、崩溃恢复与目录级持久化、桌面端封装
- [x] **v0.2**：PyTorch 推理内部探针——支持本地权重文件夹 / HF 镜像源 / 自训练快照加载，逐层激活统计、头熵矩阵、注意力热力图与 token 级交互下钻、层激活单变量对照
- [x] **v0.3**　Ollama / OpenAI 兼容推理适配器、可选预热与逐轮统计、训练快照间的权重与注意力演化回放、固定 / 线性 / 余弦学习率调度
- [x] **v0.4**：批量单变量扫参向导、离线自包含实验包导出与独立可执行程序打包
