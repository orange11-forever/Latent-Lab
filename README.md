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

## 观察什么

### 1. 推理时，模型跑得怎么样（Ollama 链路 · `v0.1 已支持`）
- 连接本机 Ollama，自动读取本地模型列表（如 `qwen3:4b`、`qwen3.5`），流式显示生成过程（支持分离展示 `thinking` 与 `response` 通道）。
- 将耗时拆成 **模型加载（`load`）｜处理输入（`prompt_eval`）｜生成输出（`eval`）** 三段，支持多次运行堆叠条形图对照。
- 严格区分 **Ollama 服务端原生报告** 与 **工作台客户端测得**（如首分块延迟 TTFT、流式分块到达速率）。

### 2. 训练时，模型是怎么一点点变的（PyTorch 链路 · `v0.1 已支持`）
- 在独立子进程中运行字符级 Transformer 训练任务（内置古诗文选集、算术与等差数列语料，也支持粘贴自定义文本）。
- 实时采集并绘制：
  - **训练损失与验证损失曲线**
  - **裁剪前总梯度 L2 范数曲线**（对数坐标）
  - **各层梯度范数热力图**（`embed` → `L0.attn / L0.mlp` → … → `head`）
  - **参数变化曲线**：区间更新量 $\|\Delta\theta\|_2$ 与距初始权重距离 $\|\theta_t - \theta_0\|_2$
  - **关键步骤快照**（`init` / `best` / `diverged` / `final`）及各层权重分布统计、生成文本演变。

### 3. 推理时，模型内部发生了哪些可测量的变化（PyTorch 推理探针 · `v0.2 已支持`）
- 支持三种权重来源：**本机 HuggingFace 权重文件夹**、**按模型名拉取（可配置 HF 镜像源如 `hf-mirror.com`）**，以及**工作台自训练产出的模型快照**。
- 在独立子进程中以 `eager attention` + `forward hook` 采集逐层激活统计（`L2 范数`、`标准差`、`最大绝对值尖峰`、`稀疏度`）与全序列因果注意力张量 `[layer, head, query, key]`。
- 支持点击任意 token 进行下钻（查看它对前文各位置的权重分配、各头归一化注意力熵、跨层隐藏状态范数及逐步生成的 Top-K 候选概率），并支持多次探针运行的层激活单变量对照。
- **明确解释边界**：界面固定提示——热力图展示的是权重数值分布，既不代表 Ollama 同名模型的内部状态，也不能单凭它断言模型为什么给出某个答案。

---

## 核心设计原则

1. **以「问题」为中心，而非堆砌图表**  
   顶层对象是研究问题（包含猜想、准备改变的控制变量、关联运行与最终结论）。支持一键「基于某次运行克隆配置，只改一个条件再跑一次」。
2. **两条数据链路绝不混在一起**  
   每次运行只属于一个固定来源（`ollama` 或 `pytorch`）。即使在 PyTorch 中用同名模型和同一句提示词重跑，采到的内部数据也只属于那次 PyTorch 运行，绝不贴回 Ollama 记录上；跨来源运行禁止叠加到同一张曲线图。
3. **每张图都标明出处，采不到就留空**  
   每张卡片底部固定展示数据来源、模型版本摘要（如 Ollama `digest`）、语料 `SHA-256`、运行编号与随机种子。Ollama 不提供的内部张量（注意力、层激活）直接留空并注明原因。
4. **自动核验单变量对照**  
   对照视图自动比对参与运行的全部配置：仅 1 处业务参数不同时标记为 `✓ 单变量对照`；多处同时改动或存在冷/热启动差异时主动给出警告。
5. **运行与查看隔离，崩溃也不丢数据**  
   训练任务在独立子进程中执行，边跑边按行追加写入本地文件。即使训练中途出现 `NaN` 发散或异常中断，仪表盘仍能正常打开并对比中断前已采集的全部数据。

---

## 技术栈

项目仅使用 **Python + TypeScript** 两种语言，围绕「必须能跑 PyTorch 探针、图表能交互下钻、训练崩溃不拖垮界面」三项核心要求选型：

| 层级 | 技术选型 | 在项目中的职责 |
|---|---|---|
| **桌面窗口外壳** | **pywebview**（基于 Windows 原生 Edge WebView2） | 提供轻量原生桌面窗口，省去重型 C++/Qt 编译链，也可随时切回浏览器打开 |
| **前端工作台** | **React 18 + TypeScript 5 + Vite 5** | 仪表盘、问题管理、运行详情下钻、单变量配置差异核对与实时状态轮询 |
| **可视化图表** | **Apache ECharts 5** | 绘制三阶段推理耗时堆叠条形图、流式到达速率曲线、多实验叠加损失曲线、对数坐标梯度曲线与分层梯度热力图 |
| **本地服务与通信** | **FastAPI + Uvicorn + httpx** | 连接本地存储、代理并采集 Ollama 流式响应、调度训练子进程、推送增量运行事件 |
| **模型与实验引擎** | **PyTorch 2.x（CUDA / CPU）** + **Ollama HTTP API** | 两条物理隔离的数据链路：Ollama 负责外部生成与计时统计；PyTorch 在独立子进程中运行训练并采集分层梯度、参数移动与权重快照 |
| **数据存储** | **自包含运行目录（JSON / JSONL / `.pt`）+ SQLite 3** | 目录是唯一事实来源（`spec.json` 只读冻结、`events.jsonl` 追加落盘）；SQLite 仅作问题与运行的轻量检索索引，损坏可随时从目录重建 |
| **自动化测试** | **Pytest + FastAPI TestClient** | 覆盖单变量核验、同种子确定性复现、训练中途崩溃恢复、跨源防混校验及删库重开测试 |

---

## 架构与存储结构

```mermaid
flowchart LR
    subgraph A["链路 A：Ollama 推理观察"]
        O1["Ollama /api/generate 流式接口"] --> O2["Ollama 采集器"]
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
    IDX --> API
    API --> UI["React + TypeScript + ECharts<br/>WebView2 桌面窗口 / 本地浏览器"]
```

每次实验运行都是 `data/runs/` 下的一个自包含文件夹（**目录是唯一事实来源**，复制文件夹即可带走整次实验，删掉 `latentlab.db` 重启也会自动从文件夹完整恢复）：

```text
Latent-Lab/
├── latentlab/
│   ├── __main__.py        # 桌面窗口（pywebview）与本地服务启动入口
│   ├── server.py          # FastAPI 路由与实时事件轮询 / SSE 流
│   ├── store.py           # 运行目录读写、配置冻结、心跳检测与索引重建
│   ├── ollama.py          # Ollama 状态探测、模型摘要记录与流式推理采集
│   ├── probe.py           # PyTorch 独立推理探针（层激活、注意力矩阵与切片查询）
│   ├── trainer.py         # PyTorch 独立训练子进程与分层梯度/快照探针
│   ├── corpus.py          # 内置训练语料与 SHA-256 校验
│   └── compare.py         # 单变量对照核验与跨链路防混规则
├── frontend/              # React 18 + TypeScript + Vite + ECharts 前端源码
├── tests/                 # 端到端自动化测试（单变量对照、崩溃恢复、删库重开）
├── prototype/             # 早期静态交互原型稿
├── start_latent_lab.bat   # Windows 一键启动脚本
└── data/                  # 本地运行数据目录（自动生成，已加入 .gitignore）
    ├── questions/q-xxxx.json
    ├── runs/run-xxxx/
    │   ├── spec.json      # 创建时冻结为只读的完整实验配置与环境信息
    │   ├── meta.json      # 所属问题、标签与备注
    │   ├── status.json    # 运行状态与起止时间
    │   ├── events.jsonl   # 追加写入的逐步/逐分块事件流
    │   └── artifacts/     # 关键步骤权重快照（snap_init / best / diverged / final）
    └── latentlab.db
```

---

## 快速开始

### 环境要求
- **操作系统**：Windows 10 / 11（自带 Edge WebView2 运行时即可打开原生桌面窗口）
- **Python**：3.11+
- **Node.js**：18+（仅构建前端时需要）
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
npm install
npm run build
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
   - 点击 `▶ 新运行` → 选择 `Ollama 推理观察` → 选择本机模型（如 `qwen3:4b`），点「填入短文示例」运行一次。
   - 打开刚跑完的记录，点击右上角 **「改一个条件重跑」**，只把提示词换成「长文示例」再跑一次。
   - 进入左侧 **「⏱ 推理耗时对照」**，即可看到单变量核验结果与三阶段堆叠耗时对比。

2. **实验 B（PyTorch 训练曲线对照）：学习率翻 10 倍会更快收敛还是开始震荡？**
   - 新建问题后，点击 `▶ 新运行` → 选择 `PyTorch 小型训练实验`，固定 `seed=42`，先跑一次 `lr=1e-3`。
   - 完成后点击 **「改一个条件重跑」**，只将学习率分别改为 `1e-2` 和 `3e-2` 各跑一次。
   - 进入左侧 **「📉 训练曲线对照」**，在同一坐标系下叠加查看损失下降速度、震荡区间、对数梯度范数峰值与各层梯度热力图，并在问题页记下你的实验结论。

---

## 运行自动化测试

测试覆盖单变量对照核验、固定种子可复现性、训练中途异常崩溃后的数据保留、跨链路防混校验，以及删除 SQLite 后的目录重建恢复：

```powershell
.\.venv\Scripts\python.exe -m pytest --basetemp=.pytest_tmp -v
```

---

## 路线图

- [x] **v0.1**：Ollama 流式推理统计与三段耗时对照、PyTorch 独立子进程训练（损失 / 分层梯度 / 参数距离 / 权重快照）、问题-猜想-单变量核验-结论闭环、崩溃恢复与目录级持久化、桌面端封装
- [x] **v0.2**：PyTorch 推理内部探针——支持本地权重文件夹 / HF 镜像源 / 自训练快照加载，逐层激活统计、头熵矩阵、注意力热力图与 token 级交互下钻、层激活单变量对照
- [ ] **v0.3**：训练快照间逐层权重差异回放与跨步注意力演化对比、Ollama 自动预热与多轮重复统计、学习率调度器扩展
- [ ] **v0.4**：批量单变量扫参向导、离线自包含实验包导出与独立可执行程序打包
