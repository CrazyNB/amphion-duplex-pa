# PA-9B：基于 9B 语音小模型的 80ms 全双工语音行动原型与流式 KV 推理

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-AmphionLive--1.0--9B-orange)](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B)
[![Hugging Face Model Card](https://img.shields.io/badge/%F0%9F%A4%97%20Model%20Card-PA--9B--v4.2--Delta-yellow)](docs/MODEL_CARD.md)
[![Hugging Face Dataset Card](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset%20Card-Showcase%20Suite-green)](docs/DATASET_CARD.md)

[English](README.md) · [Hugging Face Model Card](docs/MODEL_CARD.md) · [Dataset Card](docs/DATASET_CARD.md) · [技术分享报告（结果先行版）](docs/skydive-tech-sharing-report.md) · [完整消融技术报告](docs/TECHNICAL_REPORT.md) · [开源发布清单](docs/RELEASE_CHECKLIST.md)

> **项目边界声明**：**PA-9B (`v4.2`)** 是一个学习与工程原型项目——借一个开源 9B 全双工语音小模型（`AmphionLive-1.0-9B`，单张 A100 显存 `<20 GiB`）配合小规模合成数据（`2,880` 条），对 Skydive 这类实时全双工语音 Agent 内部的**隐空间决策头、双行非阻塞并发推理、Ring/Rolling KV Cache + 增量 KV 注入、事务控制状态机与在线 Dr. GRPO** 做了端到端推演与真机验证，尚未在大规模真实语音数据集上做 Scaling。

---

## 先看单张 A100 真机实测效果

下面两张多轨时序图均来自 **NVIDIA A100-SXM4-80GB** 上运行 `PA-9B v4.2`（`G1` GRPO 胜出组）的真实运行日志，按真实毫秒时间戳与实测音频 RMS 波形对齐：

### 1. 真人原声：空表自由说话，边听边拆单并发执行 + 增量 KV 注入（`Case F0`）

从空白任务表开始，一口气连续交代 4 件事（查杭州明天天气 → 看杭京航班 → 话头补充“早 8 点” → 搜 A100 显存规格并提到商业招标会讨论）。**人还在说下一句时**，后台已异步并发调用真实天气 API（`163.5ms`）、真实搜索 API（`488.6ms`）与 Mock 航班工具，中途把航班原地升版到 `ep=2`，累计完成 **8 次增量 KV 注入（`+549 tok`）** 且对无关闲聊自动去重（`0` 误建单）；全程 80ms 收音零阻塞（中位 `68.47ms`），话音一落直接照着最新 KV 上下文汇总播报：

![Case F0 真人原声全双工多轨实测时序图](docs/images/case_F0.png)

### 2. 5 任务同时在线边说边被插嘴：后台去回声复核现场纠偏（`Case O3`）

后台同时挂着 **5 件事**（天气、开灯、喝水提醒、空调、发邮件），助手正张嘴播报进度时，用户突然插嘴“喝水提醒不用设了直接取消掉，其他四个都照常”。主路受自己播报台词的内部自声干扰错指到最后一行 `M1 (87%)`；后台 Row-1 用剥离了助手台词的纯净人声 `u[0..t]` 花 **80ms** 复核一次，当场纠偏救回中间槽位 **`R1 (92%)`**，同时闭嘴开关概率仅 `4.2%`，嘴巴流畅说完不中断：

![Case O3 5槽位后台去回声复核纠偏救回时序图](docs/images/case_O3.png)

其余 8 组场景图谱（智能座舱 4 意图、商旅 T2 风险分层、嘴手正交、未见英文/混说工具零样本写参、无凭证转账拦截）见 [docs/skydive-tech-sharing-report.md](docs/skydive-tech-sharing-report.md)。

---

## 核心模块与推理 Infra 拆解

```mermaid
flowchart LR
    U["🎙️ 用户连续语音流"] --> E["👂 80ms 因果语音编码器 [56, 0]"]
    T0["📋 动态任务表 [TASKS]"] --> P["Chunked KV Prefill (81.2ms)<br/>钉死在 Attention Sink"]
    E --> R0["🧠 前台主路 Row-0 (9B Hybrid)<br/>Ring/Rolling KV Cache"]
    P -->|"CoW 共享 KV (0 拷贝)"| R0
    P -->|"CoW 共享 [TASKS] KV"| R1["🔎 后台并发通道 Row-1 (b=2)<br/>去回声复核 (80.9ms) + 异步 JSON Decode"]
    R0 -->|"隐空间表征 h[t]"| H["轻量决策头 Decision Heads (0.45ms)<br/>动作头 · 指针头 · 闭嘴头"]
    E -->|"48 KiB 环形音频窗"| H
    H -->|"独立闭嘴开关"| M["🔊 助手嘴巴 (播报 / 瞬间闭嘴)"]
    H -->|"触发 / 软侦察"| R1
    R1 -->|"复核动作 + 槽位 + JSON"| G["🛡️ 确定性事务仲裁器<br/>T0 / T1 版本号 / T2 高危凭证锁"]
    G --> EX["⚙️ 异步后台工具执行器"]
    EX -->|"💉 增量 KV 注入"| R0
```

- **隐空间轻量决策头（`src/pa9b/heads.py`）**：直接挂在 9B 每一帧隐空间与 48 KiB 环形音频窗上，无需 Decode 任何控制 token（CUDA Graph 单帧 **0.45ms**），每 80ms 并行输出 6 类事务动作、表内对比多槽位指针与独立闭嘴开关，实现“闭嘴不停任务 / 拦任务不掐播报”正交控制。
- **非阻塞 `b=2` 双行并发与模型层去回声复核（`src/pa9b/streaming_kv.py`）**：利用 9B Decode 受显存带宽限制的特性，`b=1 → b=2` 仅增 `1.3ms`；后台 Row-1 异步做 JSON 参数 Decode（主路 `0` 帧音频积压），并在边说打断时对纯净人声做 80ms 严格因果复核，把 5–6 槽位指针准确率翻倍。
- **`Ring/Rolling KV Cache` + `Incremental KV Injection`（`src/pa9b/streaming_kv.py`, `src/pa9b/live_server.py`）**：24 层 GatedDeltaNet 天然 `O(1)`，8 层 Full-Attention 将 `[TASKS]` 前缀钉死在 Attention Sink、滚动淘汰历史旧帧（`1.38–2.82ms`）；后台工具每返回一条结果，原地增量 Prefill 写入 Row-0 KV，不重算历史音频，大幅压低回复编造。
- **`T0 / T1 / T2` 事务控制状态机（`src/pa9b/schema.py`）**：`T0` 只读自动并发，`T1` 可逆操作用递增版本号（`Epoch`）防新旧撞车，`T2` 不可逆高危动作强制两阶段提交 + 确定性仲裁器凭证校验 + 人工接管锁（全链路 `0` 越权）。

---

## 核心实测成绩（均可由 `scripts/reproduce_tables.py --verify` 零 GPU 一键复验）

| 核心维度 | `v3` | `v4.1` | **`v4.2` 纯单行 0-Token** | **`v4.2` 双行去回声复核** |
| :--- | :---: | :---: | :---: | :---: |
| **M2 开发集「边说打断」** | 51.7% (`G1`) | 67.9% (`R`) | **72.1%** (`G1` GRPO 夺冠，S=72.5%) | — |
| **最难动作「话头改参 SUPERSEDE」** | 16.1% | 51.6% | **64.5%（4× 提升）** | — |
| **锁定盲考 M4 边说总分（72 盲测，0 泄漏）** | 31/72 (43.1%) | 31/72 (43.1%) | **35/72 (48.6%)** | **42/72 (58.3%, +15.2pp)** |
| **L1 未见新工具边说打断（24 测）** | 10/24 (41.7%) | 16/24 (66.7%) | **20/24 (83.3%)** | 18/24 (75.0%) |
| **L2 多槽位（5–6 任务）边说打断（24 测）** | 6/24 (25.0%) | 4/24 (16.7%) | **7/24 (29.2%)** | **12/24 (50.0%，3× v4.1)** |
| **未见工具 JSON 精准抽参 / T2 越权泄漏** | 5/5 · 0 漏 | 5/5 · 0 漏 | **5/5 · 0 漏** | **5/5 · 0 漏** |
| **原版 9B 聊天能力保留（Top-1 一致率）** | 93.93% | 93.30% | **93.13% (`KL=0.0500`)** | **93.13%** |

**A100-SXM4-80GB 流式 KV 基础设施实测**：
- `[TASKS]` 前缀分块预填（93 tok）：`5,112.7 ms → 81.19 ms`（**63.0× 加速**）
- Row-1 写参指令头预填（23 tok）：`1,237.3 ms → 81.85 ms`（**15.1× 加速**）
- 声道 2 环形音频窗 CUDA Graph（48 KiB，独占卡）：`5.70 ms → 0.450 ms`（**12.65× 加速**）
- Row-1 去回声 CoW 复核（32 帧 2.56s / 64 帧 5.12s）：**`80.85 ms / 81.36 ms`**（1 帧节拍内无阻塞完成）
- 8 层全注意力 Sink + 环形滑窗淘汰（`2560 → 2141` 帧）：**`1.38–2.82 ms`**，比特级保底 `[TASKS]`
- Row-0 → Row-1 CoW 混合分叉（2K 上下文）：共享 `66.91 MiB` 全注意力 KV，仅拷贝 `24.75 MiB` DeltaNet 状态（**省 73.0% 拷贝量**）

---

## 快速上手

```bash
# 1. 零 GPU 一键复验仓库内所有实测表格
python3 scripts/reproduce_tables.py --verify

# 2. 跑锁定盲测零泄漏校验（无需 GPU）与全套单元测试（需 PyTorch）
PYTHONPATH=src python3 -m unittest tests/test_m4_zero_leakage.py -v
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 3. 打包可直接上传 Hugging Face 的增量权重包（仅 LoRA + 决策头 + Model Card + 示意图，不含原版 9B）
python3 scripts/export_hf_delta_bundle.py \
  --m2-dir /path/to/v4_2_run/m2 \
  --group G1 \
  --out-dir ./release_bundle/pa9b-v4.2-delta

# 4. 用自己的真人 WAV 录音单命令跑推理与仲裁校验
PYTHONPATH=upstream/AmphionLive/model_serving:src \
python3 scripts/pa9b_infer_wav.py \
  --wav test_suite_showcase/wavs/O3_5slots_clean_ear_cancel.wav \
  --tasks examples/sample_tasks.json \
  --bundle ./release_bundle/pa9b-v4.2-delta \
  --config /path/to/m0_model.yaml \
  --checkpoint weights/AmphionLive-1.0-9B-unmerged \
  --amphion-root upstream/AmphionLive \
  --speaking --mode dual_row

# 5. 启动 A100 实时 WebSocket 服务 + 本地多轨交互控制台
PYTHONPATH=upstream/AmphionLive/model_serving:src \
python3 -m pa9b.live_server \
  --amphion-root upstream/AmphionLive \
  --config /path/to/m0_model.yaml \
  --checkpoint weights/AmphionLive-1.0-9B-unmerged \
  --m2-dir ./release_bundle/pa9b-v4.2-delta \
  --group G1 --host 0.0.0.0 --port 8765

python3 scripts/serve_local_ui.py --backend http://<gpu-host>:8765 --port 8787
```

---

## 协议与致谢

本项目代码与增量权重按 **Apache-2.0** 开源（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)），**不重新分发任何原版基座权重**；请按上游各自协议直接从官方仓库获取：
- [`AmphionLive/AmphionLive-1.0-9B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B) & [`AmphionTeam/AmphionLive`](https://github.com/AmphionTeam/AmphionLive)（Apache-2.0）
- [`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B)（蒸馏自 `Qwen/Qwen3.5-9B`）
- [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
