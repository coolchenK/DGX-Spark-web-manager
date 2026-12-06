<div align="center">

# DGX Spark Web Manager

**面向 NVIDIA DGX Spark（GB10 / ARM64）的一站式本地模型部署、API 网关与受控运维工作台**

[![CI](https://github.com/coolchenK/DGX-Spark-web-manager/actions/workflows/ci.yml/badge.svg)](https://github.com/coolchenK/DGX-Spark-web-manager/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/Platform-NVIDIA%20DGX%20Spark%20%7C%20ARM64-f97316?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-FastAPI%20%C2%B7%20React%2019%20%C2%B7%20SQLite-1c1917?style=flat-square)
![Runtimes](https://img.shields.io/badge/Runtimes-SGLang%20%C2%B7%20vLLM%20%C2%B7%20llama.cpp%20%C2%B7%20Basalt-c2410c?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-57534e?style=flat-square)](LICENSE)

[界面预览](#界面预览) · [核心功能](#核心功能) · [快速安装](#快速安装) · [接入 Magpie](#接入-magpie) · [运行时适配](#运行时与模型适配) · [OpenAI API](#openai-兼容-api) · [图片生成与分享](#图片生成超分与独立分享页) · [AI 运维](#ai-运维助手) · [本地开发](#本地开发)

<br />

<img src="docs/screenshots/dashboard-dark.png" alt="DGX Spark Web Manager 深色橙色主题 · 系统概览" width="100%" />

</div>

---

DGX Spark Web Manager 为单台 **NVIDIA DGX Spark（GB10 · 128 GiB 统一内存）** 提供从模型检索下载、容器部署与资源预检、统一 OpenAI 兼容网关、图片生成与分享，到 AI 辅助受控运维的完整中文管理界面。

项目基于 **FastAPI + SQLite + React 19 + Ant Design** 构建，采用暖炭/暖石中性表面配硬件火花橙（深色 `#f97316` / 浅色 `#c2410c`）视觉体系，支持深色、浅色与跟随系统三态切换，并针对桌面端（`1440×900`）与移动端（`390×844`）提供完整响应式布局。

---

## 界面预览

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/deployments-light.png" alt="浅色主题 · 部署实例管理" width="100%" />
      <sub><strong>浅色主题 · 部署实例管理</strong> — 状态分段筛选、即时搜索、实测统一内存与 TPS</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/wizard-dark.png" alt="四步引导式部署向导" width="100%" />
      <sub><strong>四步引导式部署向导</strong> — 多运行时切换、模型卡推荐与统一内存实时估算</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="77%" align="center">
      <img src="docs/screenshots/diagnostics-dark.png" alt="AI 运维助手与受控审批" width="100%" />
      <sub><strong>AI 运维助手</strong> — 只读诊断自动采集，主机变更生成命令、影响范围与回滚方案逐项审批</sub>
    </td>
    <td width="23%" align="center">
      <img src="docs/screenshots/mobile-overview.png" alt="移动端响应式首屏" width="100%" />
      <sub><strong>移动端首屏</strong> — 遥测、流量与告警前置直达</sub>
    </td>
  </tr>
</table>

---

## 核心功能

| 模块 | 主要能力 |
| --- | --- |
| **系统概览** | 单行硬件状态条（架构、驱动、温度、功耗、运行时长）、四列统一内存/CPU/磁盘/GPU 遥测、实时吞吐与错误率、运行中实例表及直达式告警/任务提醒 |
| **部署实例** | 四步部署向导（基础模型 → 参数推荐 → Draft Model → 预览确认）、状态筛选与搜索、启停/重启/编辑/克隆/卸载、实时容器日志、实测内存与自动 TPS 测速 |
| **模型库** | 自动扫描本地模型目录与 Hugging Face 缓存、按家族聚合基础模型与 Draft 变体、展示模型能力标签、历史测速读数与带引用检查的安全删除 |
| **Hugging Face** | 检索模型仓库、评估 DGX Spark 统一内存兼容性、按需挑选文件，并通过 aria2 多连接断点续传下载（支持暂停、恢复、取消） |
| **API 网关与 AI 服务** | 嵌入式 Magpie 统一管理对外 API Key、上游服务商、模型路由与用量统计，同页兼容旧 `dgx_` 访问密钥查看与吊销（旧 `/providers` 自动跳转 `/gateway`） |
| **图片生成与分享** | 文生图、1–3 张参考图编辑、Real-ESRGAN / SUPIR 超分与历史管理，并提供基于密钥隔离的独立分享页 `/image-studio` |
| **AI 运维助手** | 自动采集主机资源、容器、日志、任务与网关状态进行故障诊断；涉及主机 Shell 变更时生成可审阅计划，经管理员批准后交由 Host Agent 执行 |
| **任务中心 / 日志与审计** | 持久化任务队列、在线日志查看与导出、全量管理操作审计（按浏览器本地时区显示时间） |
| **系统设置** | 管理 Hugging Face 凭据、深浅/跟随系统外观切换与安全基线状态 |

> [!NOTE]
> 管理器启动时会自动发现已有推理容器，并保留其当前运行状态。外部容器标记为「已发现（非托管）」实例，卸载时需手动输入容器名确认；停止或卸载实例与永久删除本地模型文件为相互独立的操作。

---

## 系统架构速览

```mermaid
flowchart LR
  User["管理员浏览器<br/>桌面 / 移动端"] --> Manager
  Guest["分享页访客<br/>/image-studio"] --> Manager
  Client["OpenAI / Codex 客户端<br/>/v1/*"] --> Manager

  subgraph Host["NVIDIA DGX Spark (ARM64 / GB10)"]
    Manager["DGX Spark Web Manager<br/>FastAPI · SQLite · React 19"]
    Magpie["Magpie 网关<br/>127.0.0.1:3425 / 3430"]
    Agent["Host Ops Agent<br/>Unix Socket + 签名认证"]
    Runtimes["本地推理容器<br/>SGLang · vLLM · llama.cpp<br/>Basalt · Strata · Tandem"]
    ImageRT["生图与超分容器<br/>Qwen-Image-Turbo · Viggle · NitroFusion"]
  end

  Manager <-->|"代理管理页 & 桥接 /_magpie/local/v1"| Magpie
  Manager -->|"Docker Socket 托管与健康探测"| Runtimes
  Manager -->|"独立任务队列 & 认证令牌"| ImageRT
  Manager -->|"审批后执行受控主机命令"| Agent
```

---

## 快速安装

### 环境要求

- **硬件与系统**：NVIDIA DGX Spark，Ubuntu / DGX OS，`aarch64` / `arm64` 架构
- **容器环境**：Docker Engine、Docker Compose 插件与 NVIDIA Container Toolkit，当前用户具备 Docker 访问权限
- **主机工具**：Git、Python 3、`curl`、`openssl` 与 systemd（安装 Host Agent 需 `sudo`）
- **磁盘空间**：按实际模型权重、推理镜像与构建缓存预留（安装预览空间估算仅含管理器本身）

### 方式一：Docker Compose 一键安装（推荐）

```bash
git clone https://github.com/coolchenK/DGX-Spark-web-manager.git
cd DGX-Spark-web-manager

# 1. 预览安装目录、Host Agent 与执行计划
./scripts/install.sh

# 2. 正式安装并启动
./scripts/install.sh --apply
```

脚本会自动安装 Host Agent、生成或补全 `.env`（默认用户名 `admin`，首次生成随机密码并保存在 `0600` 权限的 `.env` 中）、构建镜像、启动管理器并等待 `/api/health` 就绪。

启动完成后在浏览器访问 `http://<DGX-SPARK-IP>:3000`。需要复用已有模型或 Hugging Face 缓存目录时，可在安装前指定宿主机路径：

```bash
HF_HOME_HOST=/path/to/huggingface \
MODEL_HOME_HOST=/path/to/models \
HOST_IP='<DGX-SPARK-IP>' \
./scripts/install.sh --apply
```

`HF_HOME_HOST` 指向 Hugging Face 根目录（其模型缓存位于 `hub/`），默认分别映射 `~/.cache/huggingface` 与 `~/models`。

> [!IMPORTANT]
> 安装脚本仅部署管理器与 Host Agent。模型权重、专用推理/生图镜像及下方的 Magpie 网关需按需单独准备。

<details>
<summary><strong>方式二：手动 Docker Compose 安装</strong></summary>

```bash
cp .env.example .env

# 安装 Compose 挂载所需的主机代理、密钥与 socket
sudo ./scripts/install-ops-agent.sh --apply

# 编辑 .env：填写密钥、密码、模型路径及用户/组 ID
# DOCKER_GID 可用 stat -c '%g' /var/run/docker.sock 查询
# OPS_AGENT_GID 可用 getent group dgx-spark-ops 查询
mkdir -p data
chmod 600 .env

docker compose build
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:3000/api/health
```

需提前创建模型与缓存目录，并确保 `PUID` / `PGID` 对 `data/` 和下载目录具备写权限。默认 Compose 使用主机网络、主机 PID 命名空间、GPU 与 Docker socket。

</details>

<details>
<summary><strong>方式三：原生 systemd 安装</strong></summary>

管理器也支持运行在主机 Python 虚拟环境中（推理实例仍由 Docker 托管），额外需要 Python 3.11+、Node.js 22+、Corepack 与用户级 systemd：

```bash
./scripts/install-native.sh
./scripts/install-native.sh --apply

systemctl --user status dgx-spark-web-manager.service
journalctl --user -u dgx-spark-web-manager.service -n 100 --no-pager
```

原生安装使用 `.venv-native/`、`data/native.env` 与用户级 `dgx-spark-web-manager.service`，默认监听 `0.0.0.0:3000`。需要主机诊断与计划执行时，请单独运行 `sudo ./scripts/install-ops-agent.sh --apply`，将服务用户加入 `dgx-spark-ops` 组，并在 `data/native.env` 中配置 `DGX_OPS_AGENT_KEY_FILE=/etc/dgx-spark-manager/ops-agent.key` 后重新登录用户会话。

</details>

---

## 接入 Magpie

[Magpie](https://usemagpie.ai/zh/)（[官方发行页](https://github.com/yetone/magpie-releases)）为独立运行的路由与密钥管理服务。管理器通过后端代理内嵌其控制台，并将公共 `/v1` 流量与之衔接。本仓库提供完整代理与桥接适配代码，Magpie 二进制需在主机单独安装。

### 1. 配置服务与凭据

1. 在同一主机部署 ARM64 版 Magpie，使用独立账户并持久化配置。管理器默认连接 Magpie API `127.0.0.1:3425` 与管理页 `127.0.0.1:3430`。
2. 在 Magpie 配置固定的 `MAGPIE_WEB_KEY`（至少 16 位 URL 安全字符），开启局域网共享并关闭 `MAGPIE_TRUST_PROXY`，使每个外部 Key 由 Magpie 校验。
3. 在 Magpie 创建一个专用网关 Key（供旧 Key 兼容转发与 AI 运维调用），另生成一段独立随机密钥作为本地模型桥接凭据。
4. 将以下变量写入 `.env`（原生安装写入 `data/native.env`）并重启管理器：

| 变量名 | 说明 |
| --- | --- |
| `DGX_MAGPIE_ENABLED` | 设为 `true` 启用合并网关管理 |
| `DGX_MAGPIE_WEB_KEY` | 与 Magpie 的 `MAGPIE_WEB_KEY` 保持一致 |
| `DGX_MAGPIE_GATEWAY_KEY` | 步骤 3 创建的专用 Magpie 网关 Key |
| `DGX_MAGPIE_BRIDGE_KEY` | 独立随机本地桥接凭据 |
| `DGX_FALLBACK_BASE_URL` | `http://127.0.0.1:3425/v1`（旧 Key 上游模型发现地址） |
| `DGX_FALLBACK_API_KEY` | 与 `DGX_MAGPIE_GATEWAY_KEY` 一致 |

> 通过管理 API 保存的上游配置优先级高于环境变量，升级旧部署时请同步检查 `/api/gateway/upstream`（见 [API 文档](docs/API.md)）。

### 2. 在 Magpie 中注册本地模型服务商

在 Magpie 新建一个 OpenAI 兼容服务商，**服务商 ID 固定为 `dgx-local`**：

| 字段 | 默认端口配置 |
| --- | --- |
| **Base URL** | `http://127.0.0.1:3000/_magpie/local/v1`（监听端口变更时同步调整） |
| **API Key** | 填写 `DGX_MAGPIE_BRIDGE_KEY` 的值 |
| **模型目录** | 从上述 Base URL 的 `/models` 拉取，部署启停后刷新 |
| **模型 ID 风格** | 启用服务商前缀、关闭裸模型 ID（`bareModelIDs=false`） |

> 该桥接端点仅面向本地健康推理实例，请勿指向公共 `/v1` 以免造成循环转发。完成后在面板 **API 网关与 AI 服务** 即可统一创建对外 Key、管理远程厂商，并在页面底部「现有访问密钥」区维护历史 `dgx_` Key。

---

## 从下载模型到客户端调用

1. **准备模型**：在「系统设置」配置可选 Hugging Face Token，通过「Hugging Face」页检索并下载（aria2 最多 3 文件并发、单文件 16 连接，支持断点续传），或在「模型库」扫描已有目录。
2. **创建部署**：在「部署实例」点击「新建部署」，选择模型、运行时与允许列表镜像；系统综合模型卡、本地配置、镜像能力与实时内存给出附带来源和置信度的参数建议。
3. **配置推测加速（可选）**：在模型与运行时兼容时选择 Draft Model、DSpark、DFlash 或嵌入式 MTP，合并评估内存占用。
4. **审阅预览并启动**：核对最终容器命令、挂载目录、端口、资源明细与回滚说明，确认后创建异步部署任务。主机端口留空时自动从 `8000` 起分配最小空闲端口。
5. **健康检查与自动测速**：实例健康就绪后自动完成预热和流式解码 TPS 测速，结果同时记录在实例与模型资产中。
6. **客户端接入**：在「API 网关与 AI 服务」创建 API Key，将客户端 Base URL 设为 `http://<DGX-SPARK-IP>:3000/v1`，从 `/v1/models` 选取目标模型 ID。

编辑托管部署支持新容器健康就绪后再切换以及失败自动回滚；删除模型文件前系统会自动校验部署引用，防止误删正在使用的权重。

---

## 运行时与模型适配

| 运行时 | 适配特性 | 部署前核对要点 |
| --- | --- | --- |
| **SGLang** | 工具/思考解析器、DSpark、DFlash、MTP、总 Token 槽（`max_total_tokens`）与 SSD Stream 配置 | 所选 ARM64 镜像支持目标架构、量化格式与推测算法 |
| **vLLM** | 工具/思考解析器、Draft Model、嵌入式 MTP、SM12x B12X 后端与 Orca v0.33 参数适配 | 镜像版本、权重格式与探测能力一致 |
| **llama.cpp** | GGUF、原生 ARM64/CUDA `llama-server`、mmproj 多模态、上下文与并行槽及原生 MTP | 宿主机 `/opt/llamacpp` 已具备兼容编译产物 |
| **Basalt** | `.basalt` 打包格式、常驻权重分区核算、弹性 INT8 KV 预算与健康探测 | 本机已构建 `dgx-local/basalt:*` 专用镜像 |
| **Strata / Tandem** | 面向专用 pack 与 launch contract 的 `aeon-strata`、`tandemllm` 托管与探活 | 已导入对应专用镜像与打包权重 |
| **图片运行时 (`viggle`)** | `Qwen-Image-2.1-Turbo-NVFP4`、`Viggle Turbo`、`NitroFusion2` 文生图、编辑与超分 | 本机已准备专用生图镜像与模型权重 |
| **Laya** | 决策类专用推理运行时（`/v1/decisions`） | 已构建 [`deploy/images/laya`](deploy/images/laya/README.md) 镜像 |

所有镜像均需通过服务端允许列表校验，前缀为 `dgx-local/` 的本地配方位于 [`deploy/images/`](deploy/images/)，允许列表配置见 [`backend/app/config.py`](backend/app/config.py)。完整支持矩阵见 [兼容性说明](docs/COMPATIBILITY.md)。

<details>
<summary><strong>模型专项说明（Qwen3.8 / MiniCPM5 / Draft Model / SSD Stream）</strong></summary>

- **Qwen3.8**：内置固定版本 Qwen Fixed Chat Template v22.4（见 [`backend/app/chat_templates/`](backend/app/chat_templates/)），适配工具历史与思考模式；vLLM 使用 `qwen3_xml` / `qwen3`，常规 SGLang 使用 `qwen3_coder` / `qwen3`，SSD Stream 走专用自动解析。
- **MiniCPM5**：根据聊天模板自动识别 `minicpm5` 工具与思考解析器，DSpark 需配套兼容 Draft checkpoint 与镜像。
- **Draft Model 与嵌入式 MTP**：预检阶段校验主模型与 Draft 兼容性并合并估算内存；vLLM 支持直接复用带 `mtp.*` 权重的嵌入式 MTP Head。
- **Qwen3.8 Flash Next SSD Stream**：校验 `ssd-stream.json`、sidecar 文件与对应镜像，将 SSD 上的 PLE 权重排除在常驻显存估算之外。

</details>

<details>
<summary><strong>统一内存规划与关键参数</strong></summary>

DGX Spark 上 CPU 与 GPU 共用 128 GiB 统一内存。部署预检默认按总内存 10%（最低 8 GiB）预留系统余量，**该预留用于部署前估算预警，系统层面仍需结合多实例并发实测峰值**。

| 参数 | 含义说明 |
| --- | --- |
| `context_length` | 配置的上下文长度上限，不代表运行时必然分配出等量 KV 池 |
| `max_concurrency` | 调度并发上限（SGLang 对应 `--max-running-requests`） |
| `memory_fraction` | 统一内存静态占用比例（SGLang 对应 `--mem-fraction-static`） |
| `max_total_tokens` | SGLang 实例级总 Token 槽上限，校验要求不超过 `context_length` |
| `generation_defaults.max_tokens` | 网关侧单次生成默认输出上限 |
| `disable_cuda_graph` | SGLang 关闭 CUDA Graph 以节省捕获开销，性能影响按模型实测 |

实例实际内存优先取自 NVIDIA 计算进程数据，并在必要时结合 cgroup 非文件缓存内存核算。`/v1/models` 会同时暴露配置上下文与运行时实时探测的有效容量，客户端应以接口返回元数据为准。

</details>

<details>
<summary><strong>TPS 测速口径说明</strong></summary>

内置测速先执行短预热，再发送固定**流式**生成请求（最多 `256` tokens），按 **`(总输出 tokens − 首块 tokens) / (末块时间 − 首块时间)`** 计算解码速度，排除排队与预填充耗时。缺少逐块 usage 时按首块 1 token 估算并标记 `stream_decode_estimate`。`/v1/models` 中的 `tokensPerSecond` 为最近一次成功测速值，实例卸载后模型库仍会保留历史测速记录。

</details>

---

## OpenAI 兼容 API

| 接口 | 用途 |
| --- | --- |
| `GET /v1/models` | 列出健康本地路由（含上下文、输出上限与输入模态）及已配置上游模型 |
| `GET /v1/models/{model}` | 查询指定模型路由详情 |
| `POST /v1/chat/completions` | 对话、工具调用（`tools` / `tool_calls`）、多模态与 SSE 流式响应 |
| `POST /v1/completions` | 文本补全 |
| `POST /v1/responses` / `GET /v1/responses/{id}` | Responses 协议适配（支持 gzip / zstd 请求解压与会话路由） |
| `POST /v1/images/generations` / `edits` | OpenAI 兼容文生图与参考图编辑（按需自动拉起已停止的生图实例） |
| `POST /v1/embeddings` | 向量嵌入（面向声明 `embedding` 能力的实例） |
| `POST /v1/decisions` | Laya 决策模型专用端点 |

### 关键路由行为

- **会话头透传**：Magpie 转发保留 Codex `session_id` 等会话头，避免多任务被合并到同一会话。前置 Nginx 需在 `server` 块中启用 `underscores_in_headers on;`。
- **推理强度映射**：对于原生 Flash Next（`Qwen4ExpForConditionalGeneration`）与 Qwen Fixed 模板，模型目录公布 `low / medium / xhigh` 三档（`high` 兼容映射到 `xhigh`），同时作用于 Chat Completions 与 Responses。
- **服务端采样默认值**：本地对话与补全请求的 `temperature`、`top_p`、`top_k`、`min_p`、重复惩罚等采样参数以部署保存的默认值为准，客户端传入的采样字段会被忽略；输出上限、`stop` 与思考选项保持正常透传。
- **流式保活与多模态**：本地桥接流式路径提供 15 秒 SSE 心跳与 30 分钟读超时（Magpie 代理层 10 分钟）；支持标准 `image_url`、`video_url`、data URL 及 `input_image` / `input_video` 别名。

### Python 流式调用示例

```bash
python -m pip install openai
export DGX_BASE_URL='http://<DGX-SPARK-IP>:3000/v1'
export DGX_API_KEY='替换为面板创建的网关密钥'
```

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["DGX_BASE_URL"],
    api_key=os.environ["DGX_API_KEY"],
)

models = client.models.list().data
if not models:
    raise RuntimeError("没有健康的模型路由，请先在面板启动部署")

for chunk in client.chat.completions.create(
    model=models[0].id,
    messages=[{"role": "user", "content": "请用中文介绍你能完成的任务。"}],
    stream=True,
):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

更多调用示例见 [`examples/`](examples/)，完整接口规范见 [`docs/API.md`](docs/API.md)。

---

## 图片生成、超分与独立分享页

### 图片创作与超分工作台

「图片生成」工作台面向 `viggle` 运行时家族，支持 **Qwen-Image-2.1-Turbo-NVFP4**（配方见 [`deploy/images/qwen-image-turbo/`](deploy/images/qwen-image-turbo/)）、**Viggle Turbo** 与 **NitroFusion2** 专用镜像：

- **文生图与参考图编辑**：支持多档分辨率（1024 / 1536 / 2048）、宽高比与自定义尺寸、步数、Seed 以及 1–3 张 PNG / JPEG / WebP 参考图（单张上限 16 MiB）编辑。
- **超分增强**：对任意历史结果执行 Real-ESRGAN 快速超分或 SUPIR-F 细节重建（目标长边 2048 / 4096），结果独立保存并保留原图。
- **任务队列与存储**：最多允许 4 个排队/运行中的生图任务，输入与输出持久化在 `data/image-studio/`。

### 独立分享页（`/image-studio`）

管理员可在后台「图片生成」页点击「打开独立页面 / 复制分享链接」，向外部协作者提供独立的图片创作界面，**无需管理员账号**：

- **自定义独立域名**：生产构建时通过环境变量 `VITE_IMAGE_SHARE_URL` 指定独立分享域名（例如 `https://images.example.com`，配合反向代理仅放行 `/image-studio`、`/assets/` 与 `/api/image-share/`）；未设置时默认使用本站 `/image-studio`。
- **密钥认证与权限隔离**：兼容旧 `dgx_` Key 与 Magpie 网关 Key，按密钥隔离历史记录与下载权限，仅展示该 Key 获授权且正在运行的图片模型（Magpie `dgx-local` 需暴露对应图片模型 ID）。
- **预算与安全边界**：生图请求不经过 Magpie token 计费，设有 Magpie 用量预算的 Key 会被拒绝登录。API Key 仅经请求头提交，换取加密 HttpOnly 会话 Cookie，写操作校验 CSRF，且每次下载与生成均实时复验 Key 有效性（吊销即时生效）。

---

## AI 运维助手

在 **API 网关与 AI 服务** 中配置远程在线 AI 服务商后，部署参数推荐与「AI 运维助手」会自动同步可用模型列表（经 Magpie 转发，无需在管理器重复保存厂商密钥，且自动排除本地 `dgx-local`）。

- **只读自动采集**：自动检查库存、Docker 状态、GPU/内存、端口、容器日志、任务记录与网关指标。
- **变更逐项审批**：涉及主机 Shell 操作时生成结构化执行计划，清晰呈现待执行命令、工作目录、超时、影响范围与回滚方案，经管理员点击「批准执行」后交由 Host Agent 通过签名 Unix Socket 执行。

| Host Agent 主机路径 | 用途 |
| --- | --- |
| `/run/dgx-spark-manager/ops-agent.sock` | 管理器与代理的本机 Unix Socket 通信入口 |
| `/etc/dgx-spark-manager/ops-agent.key` | 请求签名认证密钥 |
| `/usr/local/lib/dgx-spark-ops-agent/` | 代理程序目录 |
| `/var/lib/dgx-spark-ops-agent/jobs/` | 审批执行任务与输出留存 |

---

## 配置、升级、备份与卸载

<details>
<summary><strong>核心环境变量说明（完整模板见 <code>.env.example</code>）</strong></summary>

| 变量 | 说明与默认行为 |
| --- | --- |
| `DGX_SECRET_KEY` | 会话签名与凭据加密主密钥（至少 32 字符，恢复备份需保留原值） |
| `DGX_ADMIN_USERNAME` / `DGX_ADMIN_PASSWORD` | 管理员账户，默认 `admin`，密码至少 12 字符 |
| `DGX_LISTEN_HOST` / `DGX_LISTEN_PORT` | 服务监听地址与端口，默认 `0.0.0.0:3000` |
| `DGX_ALLOWED_ORIGINS` | 允许的浏览器访问来源（CORS） |
| `DGX_COOKIE_SECURE` | HTTPS 反代环境下设为 `true` |
| `HF_HOME_HOST` / `MODEL_HOME_HOST` | 宿主机 Hugging Face 与模型根目录 |
| `LLAMA_CPP_HOME_HOST` | 宿主机 llama.cpp 目录，默认 `/opt/llamacpp`（只读挂载） |
| `PUID` / `PGID` / `DOCKER_GID` / `OPS_AGENT_GID` | 容器进程用户及 Docker / Host Agent 访问组 ID |
| `DGX_DEPLOYMENT_STARTUP_TIMEOUT_SECONDS` | 实例启动超时上限，默认 `1200` 秒 |
| `DGX_MAGPIE_*` | Magpie 合并管理与本地桥接配置 |
| `DGX_FALLBACK_BASE_URL` / `DGX_FALLBACK_API_KEY` | 旧网关上游默认值（管理 API 保存值优先） |
| `DGX_UPSTREAM_MODELS_CACHE_SECONDS` | 上游模型列表缓存秒数，默认 `30` |
| `DGX_GATEWAY_THROUGHPUT_WINDOW_SECONDS` | 网关吞吐统计时间窗，默认 `300` 秒 |

更多后端项详见 [`backend/app/config.py`](backend/app/config.py)；新增 Compose 环境变量时需同步透传到 `compose.yaml`。

</details>

### 更新与备份

```bash
# Docker Compose：先备份数据库与 .env，再拉取代码、更新 Host Agent 并重建管理器
./scripts/backup.sh
git pull --ff-only
sudo ./scripts/install-ops-agent.sh --apply
./scripts/update.sh
curl -fsS http://127.0.0.1:3000/api/health

# 还原备份
./scripts/restore.sh backups/dgx-manager-YYYYMMDDTHHMMSSZ.tar.gz

# 原生 systemd 更新（自动执行 SQLite 备份）
git pull --ff-only
./scripts/update-native.sh
```

> `backup.sh` 通过 SQLite Backup API 备份 `data/manager.db` 与 `.env`，模型权重、Docker 镜像、`data/image-studio/`、独立 Magpie 配置与 Host Agent 密钥需另行备份。

### 卸载

```bash
# Compose：停止并移除管理器容器（保留数据与模型；附加 --purge 一并清理数据库）
./scripts/uninstall.sh

# 原生安装：先预览再执行
./scripts/uninstall-native.sh
./scripts/uninstall-native.sh --apply

# 单独卸载 Host Agent
./scripts/uninstall-ops-agent.sh
sudo ./scripts/uninstall-ops-agent.sh --apply
```

---

## 常见问题

<details>
<summary><strong>面板正常打开，但客户端看不到本地模型</strong></summary>

本地桥接仅发布运行中且健康检查通过的实例，Magpie 目录可能需要手动或定时刷新。请依次检查实例健康状态、网关 Key 的模型白名单、`dgx-local` 桥接地址，以及客户端 Base URL 是否以 `/v1` 结尾。

</details>

<details>
<summary><strong>对外 API Key 应该在哪里创建？</strong></summary>

启用 Magpie 后请在 **API 网关与 AI 服务** 页面的 Magpie 密钥管理中创建对外 Key；页面底部的「现有访问密钥」仅用于维护历史 `dgx_` Key，切勿将内部桥接凭据分发给客户端。

</details>

<details>
<summary><strong>合并网关页面提示 Magpie 加载失败</strong></summary>

确认独立 Magpie 服务运行正常且本机 `3425` / `3430` 端口可达，同时核对 `.env` 中 `DGX_MAGPIE_ENABLED=true` 且 `DGX_MAGPIE_WEB_KEY` 与 Magpie 配置一致。

</details>

<details>
<summary><strong>配置了很大的上下文，实际可用窗口更小</strong></summary>

配置上下文、运行时可分配的 KV Token 池（`max_total_tokens`）与单次输出上限为三个独立指标，请查看 SGLang 启动日志及 `/v1/models` 返回的有效窗口元数据。

</details>

<details>
<summary><strong>删除模型后磁盘占用仍未明显下降</strong></summary>

模型目录、Hugging Face 缓存、Docker 镜像层、构建缓存与容器日志分别占空间；删除模型任务仅移除模型权重本身，可用 `df -h` 与 `docker system df -v` 进一步定位占用来源。

</details>

<details>
<summary><strong>AI 运维助手提示 Host Agent 不可用</strong></summary>

检查 `systemctl status dgx-spark-ops-agent.socket`、socket 挂载路径、`/etc/dgx-spark-manager/ops-agent.key` 权限与 `dgx-spark-ops` 组映射。

</details>

更多排查流程见 [故障排查文档](docs/TROUBLESHOOTING.md)。

---

## 本地开发与项目结构

### 后端（Python 3.11+，容器使用 3.12）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
export DGX_SECRET_KEY='development-secret-key-change-before-production'
export DGX_ADMIN_PASSWORD='change-me-local-admin-pass'
mkdir -p data
alembic upgrade head

pytest backend/tests -q
ruff check backend host_agent
uvicorn app.main:app --app-dir backend --reload --port 3000
```

### 前端（Node.js 22+，pnpm 版本由 `frontend/package.json` 固定）

```bash
cd frontend
corepack enable
pnpm install --frozen-lockfile
pnpm test
pnpm lint
pnpm build
pnpm dev
```

Vite 开发服务默认监听 `5173` 并将 `/api` 与 `/v1` 代理至 `127.0.0.1:3000`。调试嵌入式 Magpie 面板时建议执行 `pnpm build` 后直接访问 `3000` 端口以保证同源认证路径一致。

### 目录结构

```text
backend/app/        FastAPI 路由、部署编排、多运行时适配器、图片工作台与网关代理
backend/tests/      后端与网关自动化测试
backend/migrations/ Alembic 数据库迁移脚本
frontend/src/       React 19 橙色系管理控制台与独立生图分享页
host_agent/         基于 Unix Socket 签名验证的主机运维执行代理
deploy/             systemd 单元与专用推理/生图 Docker 配方
scripts/            安装、升级、备份、恢复与卸载脚本
examples/           OpenAI SDK 调用示例
docs/               架构、接口、兼容性、排障文档与界面示例图
```

---

## 文档与许可证

| 文档 | 内容 |
| --- | --- |
| [架构说明](docs/ARCHITECTURE.md) | 运行拓扑、后端模块、信任边界与前端架构 |
| [API 文档](docs/API.md) | 管理接口、OpenAI 兼容网关、Magpie 集成与分享页接口 |
| [兼容性说明](docs/COMPATIBILITY.md) | DGX Spark 硬件基线、运行时矩阵与模型卡推荐策略 |
| [故障排查](docs/TROUBLESHOOTING.md) | 常见部署、权限、网络与存储故障处理 |
| [界面设计规范](DESIGN.md) | 橙色系双主题视觉 Token、组件规范与交互约束 |
| [产品设计](PRODUCT.md) | 产品目标与核心流程定义 |

本项目采用 [MIT 许可证](LICENSE) 开源；随仓库分发的第三方聊天模板保留其各自原始许可证（详见 [`backend/app/chat_templates/`](backend/app/chat_templates/)）。
