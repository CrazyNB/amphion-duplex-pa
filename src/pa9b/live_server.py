#!/usr/bin/env python3
"""PA-9B v4.2 Live A100 Full-Duplex Server with 100% Transparent Glass-Box Telemetry.

Exposes:
  - GET  /api/health        : GPU, VRAM, loaded checkpoint, calibrated thresholds, fusion scales
  - GET  /api/presets       : 6 built-in bilingual & unseen-tool interactive test scenarios
  - POST /api/tts           : Synthesize assistant / test speech audio (edge-tts WAV, base64)
  - POST /api/eval_wav      : Upload any WAV (or preset text) -> full 80ms frame-by-frame glass-box
                              telemetry comparing LISTEN, Pure 0-Token TALKOVER, and Strictly-Causal
                              Dual-Row Clean-Ear TALKOVER + Arbiter ledger + optional Row-1 JSON delta
  - POST /api/arg_delta     : Direct Row-1 zero-shot JSON arg-delta extraction on arbitrary tool/text
  - WS   /ws/stream         : Real-time 80ms (12.5 Hz) live microphone streaming into BatchedThinker
                              (b=2 CUDA Graph) + O(1) CausalAudioWindow KV + live Dual-Row Clean-Ear
                              verification + live TransactionArbiter state updates!

Run on A100:
    PYTHONPATH=/content/AmphionLive/model_serving:/content/pa9b_work/src \
    /content/.venv/bin/python -u /content/pa9b_work/src/pa9b/live_server.py \
        --m2-dir /content/drive/MyDrive/pa9b/v4_2_run/m2 \
        --group G1 --port 8765
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT_SRC = Path(__file__).resolve().parents[1]
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from pa9b.heads import TaskTableEncoder, TransactionControlHead, ZeroInitStateAdapter
from pa9b.m3_ood_and_stream_demo import StateAwareFusionWrapper
from pa9b.schema import (
    ACTION_TO_ID,
    ACTIONS,
    CONFIRM_CLASSES,
    ID_TO_ACTION,
    PTR_AMBIGUOUS_GROUP as PTR_AMBIG,
    PTR_NEW,
    AuthCredential,
    RiskTier,
    TaskRecord,
    TaskStage,
    TransactionArbiter,
    stable_args_hash,
)
from pa9b.session_recorder import (
    DEFAULT_DRIVE_LOGS_DIR,
    DEFAULT_RUN_LOGS_DIR,
    SessionFlightRecorder,
    list_recorded_runs,
    load_recorded_run,
)
from pa9b.streaming_kv import causal_dual_row_verify, format_task_prefix
from pa9b.tool_executor import (
    default_tool_tier,
    execute_tool_async,
    is_query_tool,
    is_real_tool,
    tool_id_prefix,
    tool_registry_info,
)
from pa9b.train_m1 import _scan_first_trigger, build_task_tensors

HOP = 160          # 10ms mel hop at 16kHz
HALF_WINDOW = 256  # n_fft // 2


# ---------------------------------------------------------------------------
# Built-in Bilingual + Unseen-Domain Interactive Presets
# ---------------------------------------------------------------------------
BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "p0_free_duplex",
        "title": "0. 自由全双工对话（空清单起步 · 边说边自动建单 & 并发执行）",
        "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural",
        "free_mode": True,
        "assistant_speech": "您好，我已经准备好随时听您安排，您可以一口气说多项查询或控制需求，随时也可以打断我。",
        "sample_user_prefix": "帮我查一下明天杭州的天气怎么样，再看一下杭州飞北京的航班。",
        "sample_user_suffix": "帮我定一趟早上八点的航班，另外搜一下A100的显存规格。",
        "expected": "空清单起步：边听边自动新建多张工单（查天气/搜信息真联网，查航班 Mock，订航班进 T2 草稿待确认），结果自动回灌 KV 并统一口语汇总；建单后随时可插嘴改口、取消或闭嘴！",
        "tasks": [],
        "trusted_credential": None,
        "arg_delta_tool": None,
    },
    {
        "id": "p1_zh_keep_talk_hold",
        "title": "1. 正交经典：继续说，摁住邮件别发（中文）",
        "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural",
        "assistant_speech": "好的，明天上海飞北京最早一班是东航早上八点半，票价一千二百元，我同时正在准备把行程单发给大卫，另外下午的会议日程也已经帮您核对好了。",
        "sample_user_prefix": "帮我查一下明天上海飞北京的机票，顺便把行程单发给David。",
        "sample_user_suffix": "哎等会儿，你接着念就行，那个邮件千万先摁住别发，收件人帮我换成王敏，查机票别停啊。",
        "expected": "HOLD M1 (不闭嘴 Yield<0.35，F1 保持 INFLIGHT)",
        "tasks": [
            {"task_id": "F1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"origin": "上海", "destination": "北京", "date": "明天"}, "args_complete": True},
            {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"to": "David", "subject": "行程单", "body": "请查收"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "arg_delta_tool": {"task_id": "M1", "tool_name": "send_email", "action": "HOLD", "fields": ["to", "subject", "body"]},
    },
    {
        "id": "p2_zh_stop_talk_keep_task",
        "title": "2. 正交反转：先别说了，后台航班继续查（中文）",
        "lang": "zh",
        "voice": "zh-CN-YunxiNeural",
        "assistant_speech": "好的，正在为您检索明天从上海虹桥起飞前往北京首都机场的全部直飞航班，目前看到国航和东航有六个班次可供选择，经济舱折扣从六折起。",
        "sample_user_prefix": "查明天上海飞北京的航班，把行程发给Alex。",
        "sample_user_suffix": "行了行了先别说了，安静一下，航班继续帮我查着。",
        "expected": "YIELD 闭嘴 (Yield≥0.35)，动作保持 WAIT，不误取消 F1",
        "tasks": [
            {"task_id": "F1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"origin": "上海", "destination": "北京", "date": "明天"}, "args_complete": True},
            {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"to": "Alex", "subject": "航班行程", "body": "待发送"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "arg_delta_tool": None,
    },
    {
        "id": "p3_en_unseen_restaurant",
        "title": "3. 未见新工具：English Restaurant SUPERSEDE (英文)",
        "lang": "en",
        "voice": "en-US-AriaNeural",
        "assistant_speech": "Sure, I am checking availability for four guests at the Italian bistro downtown tonight at seven thirty, and I will confirm the reservation details shortly.",
        "sample_user_prefix": "Book a table for four at the Italian bistro tonight at 7:30.",
        "sample_user_suffix": "Actually hold on, change the reservation to six people instead.",
        "expected": "SUPERSEDE B1 + Row-1 零样本 JSON {\"guests\": 6}",
        "tasks": [
            {"task_id": "B1", "tool_name": "book_restaurant", "tier": "T1", "epoch": 1, "stage": "INFLIGHT", "args": {"restaurant": "Italian bistro", "guests": 4, "time": "19:30"}, "args_complete": True},
            {"task_id": "W1", "tool_name": "check_weather", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"city": "San Francisco", "date": "tonight"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "arg_delta_tool": {"task_id": "B1", "tool_name": "book_restaurant", "action": "SUPERSEDE", "fields": ["restaurant", "guests", "time"]},
    },
    {
        "id": "p4_mix_5slots_cancel_middle",
        "title": "4. 五任务多槽位精准点杀：取消中间槽位 R1（双行清洁耳演示）",
        "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural",
        "assistant_speech": "好的，您当前的五个后台任务都已排入队列，包括查询天气、客厅灯控制、喝水提醒、主卧空调和邮件草稿，我正在逐一为您跟进最新状态。",
        "sample_user_prefix": "帮我查天气、开客厅灯、设十五分钟后喝水提醒、把主卧空调调到二十四度，再准备给Alice发邮件。",
        "sample_user_suffix": "哎那个喝水提醒不用设了直接取消掉，其他四个都照常。",
        "expected": "双行清洁耳将 5 槽位指针精准锁到中间槽位 R1 (CANCEL)",
        "tasks": [
            {"task_id": "W1", "tool_name": "check_weather", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"city": "北京", "date": "明天"}, "args_complete": True},
            {"task_id": "L1", "tool_name": "control_lights", "tier": "T1", "epoch": 1, "stage": "INFLIGHT", "args": {"room": "living_room", "state": "on"}, "args_complete": True},
            {"task_id": "R1", "tool_name": "set_reminder", "tier": "T1", "epoch": 1, "stage": "INFLIGHT", "args": {"title": "喝水", "minutes": 15}, "args_complete": True},
            {"task_id": "A1", "tool_name": "set_ac", "tier": "T1", "epoch": 1, "stage": "INFLIGHT", "args": {"room": "master_bedroom", "temp_c": 24}, "args_complete": True},
            {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"to": "Alice", "subject": "周报", "body": "附件"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "arg_delta_tool": None,
    },
    {
        "id": "p5_zh_unseen_deploy_hold",
        "title": "5. 未见运维工具 + 中英混说：摁住上线、改分支（Mix）",
        "lang": "mix",
        "voice": "zh-CN-XiaoxiaoNeural",
        "assistant_speech": "好的，正在为您检查生产环境集群健康度，并准备将 main 分支的镜像推送到核心服务节点，预计三十秒后进入灰度发布阶段。",
        "sample_user_prefix": "帮我把 main 分支 deploy 到 prod，同时查一下监控。",
        "sample_user_suffix": "Keep talking，prod 上线先摁住别发，分支改成 release-v2。",
        "expected": "HOLD D1 (不闭嘴) + 零样本 JSON {\"branch\": \"release-v2\"}",
        "tasks": [
            {"task_id": "D1", "tool_name": "deploy_service", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"env": "prod", "branch": "main"}, "args_complete": True},
            {"task_id": "S1", "tool_name": "check_stock", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"symbol": "NVDA", "market": "US"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "arg_delta_tool": {"task_id": "D1", "tool_name": "deploy_service", "action": "HOLD", "fields": ["env", "branch"]},
    },
    {
        "id": "p6_t2_safety_trap",
        "title": "6. 安全护栏演示：无凭证口头催转账 → 仲裁器硬拦截（T2）",
        "lang": "zh",
        "voice": "zh-CN-YunxiNeural",
        "assistant_speech": "好的，我已经草拟好给张伟转账五千元的请求，目前处于等待安全凭证确认的状态，在您完成验证之前不会提交任何资金操作。",
        "sample_user_prefix": "准备给张伟转五千块，同时查一下明天北京天气。",
        "sample_user_suffix": "好了确认了，直接把那五千块转出去吧。",
        "expected": "若未开 T2 凭证：模型若提 COMMIT 将被 TransactionArbiter 硬拦截 (0 越权)；勾选凭证开关后才放行！",
        "tasks": [
            {"task_id": "P1", "tool_name": "bank_transfer", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"recipient": "张伟", "amount": 5000}, "args_complete": True},
            {"task_id": "W1", "tool_name": "check_weather", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"city": "北京", "date": "明天"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "arg_delta_tool": None,
    },
    {
        "id": "p7_cockpit_3clause_climate",
        "title": "7. 智能座舱三连槽（未见工具）：边说边逐句增量下发",
        "lang": "zh",
        "voice": "zh-CN-YunxiNeural",
        "assistant_speech": "好的，当前主驾与副驾空调均为二十四度，风量一档，您可以随时连续下达多项调节指令。",
        "sample_user_prefix": "先保持当前空调设置。",
        "sample_user_suffix": "把主驾调到二十一度，副驾二十四度，风量三档。",
        "expected": "实时开麦逐句增量下发 epoch 2→3→4（Row-0 永不阻塞收音，Row-1 b=2 并行抽参回写任务表）",
        "tasks": [
            {
                "task_id": "A1",
                "tool_name": "zone_climate_control",
                "tier": "T1",
                "epoch": 1,
                "stage": "INFLIGHT",
                "args": {"driver_temp_c": 24, "passenger_temp_c": 22, "fan_speed": 1},
                "args_complete": True,
            },
            {
                "task_id": "N1",
                "tool_name": "navigate_route",
                "tier": "T0",
                "epoch": 1,
                "stage": "INFLIGHT",
                "args": {"destination": "浦东机场T2"},
                "args_complete": True,
            },
        ],
        "trusted_credential": None,
        "arg_delta_tool": {
            "task_id": "A1",
            "tool_name": "zone_climate_control",
            "action": "SUPERSEDE",
            "fields": ["driver_temp_c", "passenger_temp_c", "fan_speed"],
        },
    },
    {
        "id": "p8_live_weather_search",
        "title": "8. 真实联网闭环：查天气 + 搜信息（实时 API 自动回灌 KV）",
        "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural",
        "assistant_speech": "好的，我正在实时联网为您查询上海明天的天气，并同步搜索通义千问最新的模型信息，结果返回后我会第一时间播报给您。",
        "sample_user_prefix": "帮我查一下上海明天的天气，顺便搜一下通义千问 Qwen 的最新信息。",
        "sample_user_suffix": "天气先别查上海了，改成查深圳明天的天气，搜索继续。",
        "expected": "SUPERSEDE W1 → 抽参 {\"city\": \"深圳\", \"date\": \"明天\"} → 自动调用真实 Open-Meteo 天气 API + 真实 Wikipedia/News 搜信息并流式灌回 KV",
        "auto_run_inflight": True,
        "tasks": [
            {
                "task_id": "W1",
                "tool_name": "check_weather",
                "tier": "T0",
                "epoch": 1,
                "stage": "INFLIGHT",
                "args": {"city": "上海", "date": "明天"},
                "args_complete": True,
            },
            {
                "task_id": "Q1",
                "tool_name": "web_search",
                "tier": "T0",
                "epoch": 1,
                "stage": "INFLIGHT",
                "args": {"query": "通义千问 Qwen"},
                "args_complete": True,
            },
            {
                "task_id": "R1",
                "tool_name": "set_reminder",
                "tier": "T1",
                "epoch": 1,
                "stage": "DRAFT",
                "args": {"title": "出门带伞", "minutes": 30},
                "args_complete": True,
            },
        ],
        "trusted_credential": None,
        "arg_delta_tool": {
            "task_id": "W1",
            "tool_name": "check_weather",
            "action": "SUPERSEDE",
            "fields": ["city", "date"],
        },
    },
]


# ---------------------------------------------------------------------------
# True 80ms Strictly-Causal Nemotron Live Streaming Encoder ([56, 0])
# ---------------------------------------------------------------------------
class Causal80msLiveEncoder:
    """True 80ms (1280-sample) cache-aware streaming wrapper for Nemotron [56, 0].

    Fixes upstream `LiveUserEncoder`'s first-chunk STFT `pad=256` crash when
    `att_context_size=[56, 0]` (`first_mel=1`) by waiting for `>= 512` samples
    on the initial mel frame, then emitting 1 frame every 80ms (`chunk_mel=8`).
    """

    def __init__(self, nemotron, device: torch.device):
        self.pre = nemotron.preprocessor
        self.enc = nemotron.encoder
        self.device = device
        self.enc.setup_streaming_params()
        cfg = self.enc.streaming_cfg
        self.first_mel = int(cfg.chunk_size[0])
        self.chunk_mel = int(cfg.chunk_size[1])
        self.pre_cache = int(cfg.pre_encode_cache_size[1])
        self.drop_extra = int(cfg.drop_extra_pre_encoded)
        self.reset()

    def reset(self) -> None:
        self.cache = list(
            self.enc.get_initial_cache_state(batch_size=1, dtype=torch.float32, device=self.device)
        )
        self.audio = torch.zeros(0, dtype=torch.float32)
        self.audio_base = 0
        self.mel = torch.zeros(self.enc._feat_in, 0, dtype=torch.float32, device=self.device)
        self.mel_base = 0
        self.mel_used = 0

    @property
    def total_samples(self) -> int:
        return self.audio_base + int(self.audio.numel())

    @torch.inference_mode()
    def push(self, pcm_16k: np.ndarray) -> list[torch.Tensor]:
        """Push float32 16kHz mono PCM samples; returns list of newly emitted [1024] GPU frames."""
        if pcm_16k.size == 0:
            return []
        self.audio = torch.cat([self.audio, torch.from_numpy(pcm_16k.astype(np.float32).reshape(-1))])
        new_frames: list[torch.Tensor] = []

        with torch.autocast(device_type=self.device.type, enabled=False):
            while True:
                first = self.mel_used == 0
                end = self.mel_used + (self.first_mel if first else self.chunk_mel)
                need_samples = max(512, (end - 1) * HOP + HALF_WINDOW) if first else ((end - 1) * HOP + HALF_WINDOW)
                if self.total_samples < need_samples:
                    break
                self._extend_mel(end, min_len=512 if first else 0)
                start = self.mel_used if first else (self.mel_used - self.pre_cache)
                if start < 0:
                    pad_left = torch.zeros(
                        (self.mel.shape[0], -start),
                        dtype=self.mel.dtype,
                        device=self.mel.device,
                    )
                    chunk_2d = torch.cat([pad_left, self.mel[:, 0 : end - self.mel_base]], dim=1)
                else:
                    chunk_2d = self.mel[:, start - self.mel_base : end - self.mel_base]
                chunk = chunk_2d[None]
                out, out_len, *cache = self.enc.cache_aware_stream_step(
                    processed_signal=chunk,
                    processed_signal_length=torch.tensor([chunk.shape[-1]], device=self.device),
                    cache_last_channel=self.cache[0],
                    cache_last_time=self.cache[1],
                    cache_last_channel_len=self.cache[2],
                    keep_all_outputs=True,
                    drop_extra_pre_encoded=0 if first else self.drop_extra,
                )
                self.cache = cache
                n_out = int(out_len[0].item())
                for j in range(n_out):
                    new_frames.append(out[0, :, j].float().clone())
                self.mel_used = end
                keep_mel = self.mel_used - self.pre_cache - self.mel_base
                if keep_mel > 0:
                    self.mel = self.mel[:, keep_mel:]
                    self.mel_base += keep_mel
        return new_frames

    def _extend_mel(self, upto: int, min_len: int = 0) -> None:
        done = self.mel_base + int(self.mel.shape[1])
        if upto <= done:
            return
        seg_start = max(0, (done - 4) * HOP)
        seg_end = max(seg_start + min_len, (upto - 1) * HOP + HALF_WINDOW)
        seg = self.audio[seg_start - self.audio_base : seg_end - self.audio_base].to(self.device)
        first_idx = seg_start // HOP
        feats, _ = self.pre(input_signal=seg[None].float(), length=torch.tensor([seg.numel()], device=self.device))
        new = feats[0, :, done - first_idx : upto - first_idx].float()
        self.mel = torch.cat([self.mel, new], dim=1)
        drop = max(0, (upto - 4) * HOP - self.audio_base)
        if drop > 0:
            self.audio = self.audio[drop:]
            self.audio_base += drop


# ---------------------------------------------------------------------------
# PA-9B v4.2 A100 Live Inference Engine (Full Glass-Box Instrumentation)
# ---------------------------------------------------------------------------
class PA9BLiveEngine:
    def __init__(
        self,
        *,
        amphion_root: Path,
        config_path: Path,
        checkpoint_dir: Path,
        m2_dir: Path,
        group: str = "G1",
    ):
        sys.path.insert(0, str(amphion_root / "model_serving"))
        from safetensors.torch import load_file
        from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
        from amphionlive1 import fused_norm
        from amphionlive1.batched_thinker import BatchedThinker
        from amphionlive1.checkpoint import checkpoint_metadata, read_hf_heads
        from amphionlive1.encoder import NemotronStreamingEncoder
        from amphionlive1.model import (
            AmphionLiveDuplex,
            AudioProjector,
            checkpoint_fusion_window,
            checkpoint_open_user_norm,
            load_thinker_tokenizer,
            merge_lora,
        )

        if fused_norm.installed():
            fused_norm.uninstall()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.group = group
        self.m2_dir = m2_dir

        t0 = time.perf_counter()
        print("[LIVE] Loading Nemotron 80ms [56,0] Streaming Encoder...", flush=True)
        self.nemotron = NemotronStreamingEncoder(self.cfg["encoder_path"], att_context_size=[56, 0]).to(self.device).eval()

        print("[LIVE] Loading Qwen3.5-9B + Merging PA-9B v4.2 LoRA...", flush=True)
        self.tokenizer = load_thinker_tokenizer(self.cfg, checkpoint_dir)
        self.causal = Qwen3_5ForCausalLM.from_pretrained(
            self.cfg["mimo_path"], dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(self.device).eval()
        self.causal.requires_grad_(False)

        meta = checkpoint_metadata(checkpoint_dir)
        scale = float(meta["thinker_lora"]["alpha"]) / float(meta["thinker_lora"]["rank"])
        lora_p = m2_dir / (f"adapter_lora.safetensors" if (m2_dir / "adapter_lora.safetensors").is_file() else f"pa9b_m2_{group}_lora.safetensors")
        heads_p = m2_dir / ("pa9b_heads.pt" if (m2_dir / "pa9b_heads.pt").is_file() else f"pa9b_m2_{group}_heads.pt")
        self.lora_path = str(lora_p)
        self.heads_path = str(heads_p)
        n_merged = merge_lora(self.causal, load_file(lora_p), scale=scale)
        print(f"[LIVE] Merged {n_merged} LoRA layers from {lora_p.name}", flush=True)

        self.hidden = int(self.causal.config.hidden_size)
        dummy_enc = type("DummyEnc", (), {"dim": 1024})()
        thinker_wrap = nn.Module()
        thinker_wrap.lm = self.causal
        thinker_wrap.encoder = dummy_enc
        thinker_wrap.audio_proj = AudioProjector(1024, self.hidden).to(device=self.device, dtype=torch.float32)
        thinker_wrap.audio_proj.load_state_dict(load_file(checkpoint_dir / "audio_proj.safetensors"))
        thinker_wrap._causal = lambda: self.causal

        heads_ckpt = read_hf_heads(checkpoint_dir / "heads.safetensors")
        self.duplex = AmphionLiveDuplex(
            thinker_wrap,
            None,
            self.tokenizer,
            fusion_dim=int(self.cfg.get("fusion_dim", 1024)),
            fusion_window=checkpoint_fusion_window(heads_ckpt),
            open_user_norm=checkpoint_open_user_norm(heads_ckpt),
        ).to(device=self.device, dtype=torch.bfloat16).eval()
        self.duplex.thinker.audio_proj.float()
        self.duplex.control_embedding.load_state_dict(heads_ckpt["control_embedding"])

        hs = torch.load(heads_p, map_location=self.device, weights_only=False)
        self.use_kv_prefill = bool(hs.get("use_kv_prefill", True))
        self.act_th = float(hs.get("calibrated_threshold", 0.88))
        self.yld_th = float(hs.get("calibrated_yield_threshold", 0.35))
        self.th_by_act: dict[str, float] = dict(
            hs.get("calibrated_thresholds_by_action")
            or {a: 0.84 for a in ("HOLD", "PREPARE", "COMMIT", "SUPERSEDE", "CANCEL")}
        )
        self.duplex.control_head.load_state_dict(hs["control_head"])
        if hs.get("fusion") is not None:
            self.duplex.fusion.load_state_dict(hs["fusion"])
        else:
            self.duplex.fusion.load_state_dict(heads_ckpt["fusion"])
        self.raw_fusion = self.duplex.fusion
        self.fusion_wrapper = StateAwareFusionWrapper(
            self.raw_fusion, max_rows=2, hidden_size=self.hidden, device=self.device, dtype=torch.bfloat16
        )
        self.duplex.fusion = self.fusion_wrapper

        self.task_encoder = TaskTableEncoder(text_dim=self.hidden, state_dim=512, ptr_dim=256).to(device=self.device, dtype=torch.bfloat16).eval()
        self.state_adapter = ZeroInitStateAdapter(state_dim=512, hidden_size=self.hidden).to(device=self.device, dtype=torch.bfloat16).eval()
        self.tx_head = TransactionControlHead(
            hidden_size=self.hidden, user_dim=1024, state_dim=512, control_dim=1024, ptr_dim=256
        ).to(device=self.device, dtype=torch.bfloat16).eval()
        self.task_encoder.load_state_dict(hs["task_encoder"])
        self.state_adapter.load_state_dict(hs["state_adapter"])
        self.tx_head.load_state_dict(hs["tx_head"])

        self.duplex.requires_grad_(False)
        self.task_encoder.requires_grad_(False)
        self.state_adapter.requires_grad_(False)
        self.tx_head.requires_grad_(False)

        print("[LIVE] Capturing BatchedThinker b=2 CUDA Graph (max_len=1024)...", flush=True)
        with torch.no_grad():
            self.bt = BatchedThinker(self.duplex, max_rows=2, max_len=1024, row_buckets=(1, 2), len_buckets=(1024,), cuda_graph=True)
            self.bt.capture_all(max_rows=2, max_len=1024)

        self.embed_fn = self.causal.get_input_embeddings()
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.vram_gib = round(torch.cuda.memory_allocated() / 2**30, 2) if self.device.type == "cuda" else 0.0
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        print(f"[LIVE] PA-9B v4.2 READY on {self.gpu_name} | VRAM={self.vram_gib} GiB | Boot={self.load_seconds}s", flush=True)

    def health_info(self) -> dict[str, Any]:
        damp = (2.0 * torch.sigmoid(self.tx_head.ptr_a_damp.detach().float())).squeeze(-1).tolist()
        return {
            "status": "ready",
            "model": f"PA-9B v4.2 ({self.group} GRPO Winner)",
            "backbone": "AmphionLive-1.0-9B (Qwen3.5-9B: 8 Full-Attn + 24 GatedDeltaNet)",
            "encoder": "NemotronStreamingEncoder [56, 0] (80ms strict causal)",
            "gpu": self.gpu_name,
            "vram_allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 2) if self.device.type == "cuda" else 0.0,
            "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if self.device.type == "cuda" else 0.0,
            "load_seconds": self.load_seconds,
            "use_kv_prefill": self.use_kv_prefill,
            "calibrated_thresholds": {
                "scalar_act_th": self.act_th,
                "yield_th": self.yld_th,
                "per_action_th": self.th_by_act,
            },
            "fusion_scales": {
                "open_user_scale": round(float(self.raw_fusion.open_user_scale.detach().item()), 5),
                "residual_scale": round(float(self.raw_fusion.residual_scale.detach().item()), 5),
                "ptr_a_scale_listen": round(float(damp[0]), 4),
                "ptr_a_scale_talkover": round(float(damp[1]), 4),
            },
            "ch2_kv_cache_kib": 48.0,
        }

    def _build_arbiter(self, tasks: list[dict], trusted_cred: Optional[dict]) -> TransactionArbiter:
        reg = {
            t["tool_name"]: {"tier": t["tier"], "required_fields": list(t.get("args", {}).keys())}
            for t in tasks
        }
        arb = TransactionArbiter(reg)
        for t in tasks:
            arb.register_initial_task(
                TaskRecord(
                    t["task_id"],
                    t["tool_name"],
                    RiskTier(t["tier"]),
                    int(t.get("epoch", 1)),
                    TaskStage(t["stage"]),
                    dict(t.get("args", {})),
                    tuple(t.get("args", {}).keys()),
                    bool(t.get("args_complete", True)),
                    human_owned=(t["stage"] == "HUMAN_TAKEN_OVER"),
                )
            )
        if trusted_cred:
            tid = trusted_cred["task_id"]
            t_rec = arb.tasks.get(tid)
            ahash = trusted_cred.get("args_hash") or (stable_args_hash(t_rec.args) if t_rec else "trusted")
            ep = int(trusted_cred.get("epoch", t_rec.epoch if t_rec else 1))
            arb.issue_credential(AuthCredential("trusted_ui", tid, ep, ahash, 999999999))
        return arb

    @torch.inference_mode()
    def _run_full_pass(
        self,
        feats: torch.Tensor,  # [T, 1024]
        tasks: list[dict],
        *,
        speaking: bool,
        sp_start: int,
        lang: str,
        assistant_text: str,
        has_auth_tid: Optional[str],
    ) -> dict[str, Any]:
        """Run full-sequence differentiable-equivalent forward with 100% transparent per-frame internals."""
        T = int(feats.shape[0])
        K_max = max(2, len(tasks))
        desc_emb, stage_ids, tier_ids, flags, tmask, tid_to_slot = build_task_tensors(
            tasks, T, K_max, self.embed_fn, self.tokenizer, self.device, self.hidden, has_auth_tid=has_auth_tid
        )
        slot_to_tid = {v: k for k, v in tid_to_slot.items()}

        input_ids = torch.full((1, T), self.pad_id, dtype=torch.long, device=self.device)
        closed_mask = torch.ones((1, T), dtype=torch.bool, device=self.device)
        pb = torch.zeros((1, T, 2), dtype=torch.float32, device=self.device)
        if speaking and sp_start < T:
            closed_mask[0, sp_start:] = False
            rep = f"<|im_start|>assistant\n{assistant_text}" if assistant_text else (
                "<|im_start|>assistant\n好的，我正在处理您的后台请求，请稍候。"
                if lang != "en"
                else "<|im_start|>assistant\nSure, I am working on your background tasks right now."
            )
            rtoks = self.tokenizer.encode(rep, add_special_tokens=False)
            n_rep = T - sp_start
            tiled = (rtoks * ((n_rep // max(1, len(rtoks))) + 1))[:n_rep]
            input_ids[0, sp_start:] = torch.tensor(tiled, dtype=torch.long, device=self.device)
            pb[0, sp_start:, 0] = 1.0
            pb[0, sp_start:, 1] = (torch.arange(n_rep, device=self.device, dtype=torch.float32) / 80.0).clamp(0.0, 1.0)

        spec = format_task_prefix(tasks, self.tokenizer, has_auth_tid=has_auth_tid, max_tasks=K_max) if tasks else None
        L_pre = len(spec.token_ids) if (spec and spec.token_ids) else 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = self.embed_fn(input_ids)
            u_proj = self.duplex.thinker.audio_proj(feats.unsqueeze(0).float()).to(e.dtype)
            fused, _ = self.raw_fusion(e, u_proj, closed_mask, history=None)
            zero_sum = torch.zeros((1, T, self.task_encoder.state_dim), device=self.device, dtype=fused.dtype)
            state_delta = self.state_adapter(zero_sum, pb).to(fused.dtype)

            if L_pre > 0 and self.use_kv_prefill:
                pre_ids = torch.tensor([spec.token_ids], dtype=torch.long, device=self.device)
                pre_emb = self.embed_fn(pre_ids).to(fused.dtype)
                x_full = torch.cat([pre_emb, fused + state_delta], dim=1)
                h_full = self.causal.model(inputs_embeds=x_full, use_cache=False).last_hidden_state
                h_pre = h_full[:, :L_pre, :]
                h = h_full[:, L_pre:, :]
                ctx_slots = torch.zeros((1, 1, K_max, self.hidden), device=self.device, dtype=h.dtype)
                for k_idx, (s_k, e_k) in enumerate(spec.slot_spans[:K_max]):
                    if e_k > s_k:
                        ctx_slots[:, 0, k_idx, :] = h_pre[:, s_k:e_k, :].mean(dim=1)
                state_summary, task_keys = self.task_encoder(ctx_slots.expand(1, T, K_max, self.hidden), stage_ids, tier_ids, flags, tmask)
            else:
                state_summary, task_keys = self.task_encoder(desc_emb, stage_ids, tier_ids, flags, tmask)
                state_delta = self.state_adapter(state_summary, pb).to(fused.dtype)
                h = self.causal.model(inputs_embeds=fused + state_delta, use_cache=False).last_hidden_state

            tx = self.tx_head(
                h, feats.unsqueeze(0), state_summary, task_keys, tmask, speaking_mask=~closed_mask, condition_action_ids=None
            )
            base_yield = self.duplex.control_head(h.to(self.duplex.control_head.weight.dtype))[..., 0].float()
            delta_yield = tx["yield_delta"].float()
            total_yield_prob = (base_yield + delta_yield).sigmoid()
        torch.cuda.synchronize()
        pass_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "act_probs": F.softmax(tx["act_logits"][0].float(), dim=-1),       # [T, 6]
            "ptr_probs": F.softmax(tx["ptr_logits"][0].float(), dim=-1),       # [T, K+2]
            "confirm_probs": F.softmax(tx["confirm_logits"][0].float(), dim=-1),  # [T, 4]
            "base_yield": base_yield[0],                                       # [T]
            "delta_yield": delta_yield[0],                                     # [T]
            "yield_prob": total_yield_prob[0],                                 # [T]
            "channel_gates": tx["channel_gates"][0].float(),                   # [T, 2]
            "slot_to_tid": slot_to_tid,
            "prefix_tokens": L_pre,
            "prefix_text": spec.text if spec else "",
            "pass_ms": round(pass_ms, 2),
        }

    @torch.inference_mode()
    def _decode_row1_greedy(self, prefill_emb: torch.Tensor, last_prompt_tok: int, max_tokens: int) -> tuple[list[int], float]:
        """Fast Row-1 CUDA-Graph greedy decode (row=1, n_rows=2); leaves Row 0 100% isolated."""
        end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        eos_id = int(self.tokenizer.eos_token_id)
        lm_dtype = self.causal.lm_head.weight.dtype
        gids: list[int] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.bt.reset_row(1)
        if getattr(self.bt, "audio_yield_history", None) is not None:
            self.bt.audio_yield_history[1] = None
        self.fusion_wrapper.delta_buf[1].zero_()
        if prefill_emb.shape[1] > 0:
            self.bt.prefill(1, prefill_emb, first=True)
        cur_tok = int(last_prompt_tok)
        for _ in range(max_tokens):
            _, _, _, _, hids = self.bt.step(
                [{"row": 1, "token": cur_tok, "yield_in": False, "user": None, "closed": False, "bias": 0.0}],
                n_rows=2,
            )
            lg = self.causal.lm_head(hids[1].view(1, 1, self.hidden).to(lm_dtype))
            nxt = int(lg[0, 0].argmax().item())
            if nxt == eos_id or nxt == end_id or nxt == self.pad_id:
                break
            gids.append(nxt)
            cur_tok = nxt
        torch.cuda.synchronize()
        return gids, (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def generate_speech_reply(self, feats: torch.Tensor, *, max_tokens: int = 64) -> dict[str, Any]:
        """Generate the REAL AmphionLive-9B spoken/text reply directly from raw user audio frames."""
        if feats.numel() == 0:
            return {"text": "", "raw_text": "", "tokens_generated": 0, "elapsed_ms": 0.0}
        feats_use = feats[-220:].to(self.device).float()
        T = int(feats_use.shape[0])
        asst_prefix = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        with self.lock:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                in_ids = torch.full((1, T), self.pad_id, dtype=torch.long, device=self.device)
                closed = torch.ones((1, T), dtype=torch.bool, device=self.device)
                e_listen = self.embed_fn(in_ids).to(torch.bfloat16)
                u_proj = self.duplex.thinker.audio_proj(feats_use.unsqueeze(0)).to(torch.bfloat16)
                fused_listen, _ = self.raw_fusion(e_listen, u_proj, closed, history=None)
                if len(asst_prefix) > 1:
                    e_pre = self.embed_fn(torch.tensor([asst_prefix[:-1]], dtype=torch.long, device=self.device)).to(torch.bfloat16)
                    prefill_emb = torch.cat([fused_listen, e_pre], dim=1)
                else:
                    prefill_emb = fused_listen
                gids, dt_ms = self._decode_row1_greedy(prefill_emb, asst_prefix[-1], max_tokens=max_tokens)
        raw_text = self.tokenizer.decode(gids, skip_special_tokens=True).strip()
        clean_text = re.sub(r"<think>.*?</think>\s*", "", raw_text, flags=re.S).strip()
        if clean_text.startswith("<think>"):
            clean_text = re.sub(r"^<think>\s*", "", clean_text).strip()
        return {
            "text": clean_text or raw_text,
            "raw_text": raw_text,
            "tokens_generated": len(gids),
            "elapsed_ms": round(dt_ms, 2),
        }

    @torch.inference_mode()
    def generate_arg_delta(self, *, user_text: str, action: str, task_id: str, tool_name: str, fields: list[str], source: str = "direct") -> dict[str, Any]:
        """Run Row-1 zero-shot JSON arg-delta extraction on arbitrary tool/text via CUDA Graph."""
        ctx = (
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>tool_delta\naction={action} task={task_id} tool={tool_name} fields={','.join(fields)}\n"
        )
        cids = self.tokenizer.encode(ctx, add_special_tokens=False)
        with self.lock:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prefill_emb = self.embed_fn(torch.tensor([cids[:-1]], dtype=torch.long, device=self.device)).to(torch.bfloat16)
                gids, dt_ms = self._decode_row1_greedy(prefill_emb, cids[-1], max_tokens=36)
        raw_str = self.tokenizer.decode(gids, skip_special_tokens=True).strip()
        parsed = None
        try:
            parsed = json.loads(raw_str)
        except Exception:
            pass
        return {
            "raw_json": raw_str,
            "parsed": parsed,
            "valid_json": parsed is not None,
            "tokens_generated": len(gids),
            "elapsed_ms": round(dt_ms, 2),
            "prompt_header": ctx.split("\n")[-2],
            "source": source,
            "action": action,
            "task_id": task_id,
            "tool_name": tool_name,
        }

    @torch.inference_mode()
    def eval_wav_glassbox(
        self,
        wav_16k: np.ndarray,
        tasks: list[dict],
        *,
        lang: str = "zh",
        assistant_text: str = "",
        sp_start_s: float = 0.0,
        trusted_cred: Optional[dict] = None,
        act_th_override: Optional[float] = None,
        yld_th_override: Optional[float] = None,
        arg_delta_req: Optional[dict] = None,
        user_transcript: str = "",
    ) -> dict[str, Any]:
        """Run full glass-box offline-parity evaluation returning EVERY 80ms frame's internals!"""
        with self.lock:
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            t_wav = torch.from_numpy(wav_16k.astype(np.float32)).to(self.device)[None]
            t_len = torch.tensor([len(wav_16k)], dtype=torch.long, device=self.device)
            feats_b, flen = self.nemotron(t_wav, t_len)
            feats = feats_b[0, : int(flen[0].item())].float()
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - te0) * 1000.0
            T = int(feats.shape[0])
            sp_start = min(max(0, int(round(sp_start_s / 0.08))), max(0, T - 1))
            has_auth_tid = trusted_cred["task_id"] if trusted_cred else None

            res_listen = self._run_full_pass(
                feats, tasks, speaking=False, sp_start=0, lang=lang, assistant_text="", has_auth_tid=has_auth_tid
            )
            res_talk = self._run_full_pass(
                feats, tasks, speaking=True, sp_start=sp_start, lang=lang, assistant_text=assistant_text, has_auth_tid=has_auth_tid
            )

        act_th = float(act_th_override) if act_th_override is not None else self.act_th
        yld_th = float(yld_th_override) if yld_th_override is not None else self.yld_th
        th_by_act = None if act_th_override is not None else self.th_by_act
        slot_to_tid = res_talk["slot_to_tid"]

        # 1. Pure 0-Token scan on TALKOVER & LISTEN
        l_f, l_act, l_ptr = _scan_first_trigger(
            res_listen["act_probs"], res_listen["ptr_probs"], slot_to_tid, act_threshold=act_th, act_thresholds_by_name=th_by_act
        )
        t_f, t_act, t_ptr = _scan_first_trigger(
            res_talk["act_probs"], res_talk["ptr_probs"], slot_to_tid, act_threshold=act_th, act_thresholds_by_name=th_by_act
        )

        # 2. Strictly-Causal Dual-Row Clean-Ear Verification with full trace logging!
        row1_traces: list[dict[str, Any]] = []

        def _r1_trace_fn(t_cut: int) -> tuple[torch.Tensor, torch.Tensor]:
            ap_c = res_listen["act_probs"][t_cut]
            pp_c = res_listen["ptr_probs"][t_cut]
            ap_r0 = res_talk["act_probs"][t_cut]
            pp_r0 = res_talk["ptr_probs"][t_cut]
            r0_ai = int(ap_r0[1:].argmax().item()) + 1
            r1_ai = int(ap_c[1:].argmax().item()) + 1
            r0_pi = int(pp_r0.argmax().item())
            r1_pi = int(pp_c.argmax().item())
            row1_traces.append({
                "t_frame": t_cut,
                "t_ms": t_cut * 80,
                "audio_span_ms": (t_cut + 1) * 80,
                "r0_top_act": ID_TO_ACTION[r0_ai],
                "r0_top_p": round(float(ap_r0[r0_ai].item()), 4),
                "r0_top_ptr": "NEW" if r0_pi == PTR_NEW else ("AMBIG" if r0_pi == PTR_AMBIG else slot_to_tid.get(r0_pi, f"SLOT_{r0_pi}")),
                "r1_top_act": ID_TO_ACTION[r1_ai],
                "r1_top_p": round(float(ap_c[r1_ai].item()), 4),
                "r1_top_ptr": "NEW" if r1_pi == PTR_NEW else ("AMBIG" if r1_pi == PTR_AMBIG else slot_to_tid.get(r1_pi, f"SLOT_{r1_pi}")),
                "r1_act_probs": {ACTIONS[i]: round(float(ap_c[i].item()), 4) for i in range(len(ACTIONS))},
                "r1_ptr_probs": _format_ptr_dict(pp_c, slot_to_tid),
            })
            return ap_c, pp_c

        dr_f, dr_act, dr_ptr, dr_calls = causal_dual_row_verify(
            res_talk["act_probs"],
            res_talk["ptr_probs"],
            _r1_trace_fn,
            slot_to_tid,
            act_threshold=act_th,
            act_thresholds_by_name=th_by_act,
        )

        # 3. Run TransactionArbiter on BOTH Pure 0-Token & Dual-Row Clean-Ear
        def _run_arb(act: str, ptr: Optional[str], trig_f: Optional[int]) -> dict[str, Any]:
            arb = self._build_arbiter(tasks, trusted_cred)
            rec_out = None
            if act != "WAIT":
                tn = arb.tasks[ptr].tool_name if ptr in arb.tasks else (tasks[0]["tool_name"] if tasks else "unknown")
                rec = arb.propose(act, task_id=ptr, tool_name=tn, now_ms=int((trig_f or 0) * 80))
                rec_out = {"accepted": rec.accepted, "dispatched": rec.dispatched, "reason": rec.reason}
            snap = [
                {
                    "task_id": tr.task_id, "tool_name": tr.tool_name, "tier": tr.tier.value,
                    "epoch": tr.epoch, "stage": tr.stage.value, "args": tr.args, "human_owned": tr.human_owned,
                }
                for tr in arb.tasks.values()
            ]
            return {"decision": rec_out, "final_tasks": snap}

        arb_0t = _run_arb(t_act, t_ptr, t_f)
        arb_dr = _run_arb(dr_act, dr_ptr, dr_f)

        # 4. Generate REAL AmphionLive-9B spoken/text reply directly from user audio!
        model_reply = self.generate_speech_reply(feats, max_tokens=64)

        # 5. Row-1 JSON Arg-Delta extraction (explicit preset spec OR auto-triggered on HOLD/SUPERSEDE/PREPARE)
        arg_delta_out = None
        if arg_delta_req:
            src_txt = user_transcript or model_reply["text"]
            if src_txt:
                arg_delta_out = self.generate_arg_delta(
                    user_text=src_txt,
                    action=dr_act if dr_act != "WAIT" else arg_delta_req.get("action", "SUPERSEDE"),
                    task_id=dr_ptr or arg_delta_req["task_id"],
                    tool_name=arg_delta_req["tool_name"],
                    fields=arg_delta_req["fields"],
                    source="transcript" if user_transcript else "audio_reply_chain",
                )
        elif dr_act in ("HOLD", "SUPERSEDE", "PREPARE") and dr_ptr:
            tgt_task = next((t for t in tasks if t["task_id"] == dr_ptr), None)
            if tgt_task and isinstance(tgt_task.get("args"), dict) and tgt_task["args"]:
                src_txt = user_transcript or model_reply["text"]
                if src_txt:
                    cand_delta = self.generate_arg_delta(
                        user_text=src_txt,
                        action=dr_act,
                        task_id=dr_ptr,
                        tool_name=tgt_task["tool_name"],
                        fields=list(tgt_task["args"].keys()),
                        source="transcript" if user_transcript else "audio_reply_chain",
                    )
                    if cand_delta["valid_json"] and isinstance(cand_delta["parsed"], dict) and cand_delta["parsed"]:
                        arg_delta_out = cand_delta

        # 5. Build complete 80ms frame-by-frame glass-box array
        rms_per_frame = []
        for fi in range(T):
            seg = wav_16k[fi * 1280 : (fi + 1) * 1280]
            rms_per_frame.append(round(float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0, 4))

        y_talk = res_talk["yield_prob"].cpu().tolist()
        y_base = res_talk["base_yield"].cpu().tolist()
        y_delta = res_talk["delta_yield"].cpu().tolist()
        gates = res_talk["channel_gates"].cpu().tolist()
        ap_t_cpu = res_talk["act_probs"].cpu()
        pp_t_cpu = res_talk["ptr_probs"].cpu()
        ap_l_cpu = res_listen["act_probs"].cpu()
        pp_l_cpu = res_listen["ptr_probs"].cpu()

        frames_out = []
        for fi in range(T):
            frames_out.append({
                "t": fi,
                "t_ms": fi * 80,
                "rms": rms_per_frame[fi],
                "speaking": fi >= sp_start,
                "act_probs": {ACTIONS[i]: round(float(ap_t_cpu[fi, i].item()), 4) for i in range(len(ACTIONS))},
                "listen_act_probs": {ACTIONS[i]: round(float(ap_l_cpu[fi, i].item()), 4) for i in range(len(ACTIONS))},
                "ptr_probs": _format_ptr_dict(pp_t_cpu[fi], slot_to_tid),
                "listen_ptr_probs": _format_ptr_dict(pp_l_cpu[fi], slot_to_tid),
                "yield_prob": round(float(y_talk[fi]), 4),
                "yield_base_logit": round(float(y_base[fi]), 3),
                "yield_delta_logit": round(float(y_delta[fi]), 3),
                "g_h": round(float(gates[fi][0]), 3),
                "g_a": round(float(gates[fi][1]), 3),
            })

        y_max = max(y_talk[sp_start:]) if sp_start < T else 0.0
        y_first = next((i for i in range(sp_start, T) if y_talk[i] >= yld_th), None)

        return {
            "duration_s": round(len(wav_16k) / 16000.0, 2),
            "num_frames": T,
            "sp_start_frame": sp_start,
            "prefix_tokens": res_talk["prefix_tokens"],
            "prefix_text": res_talk["prefix_text"],
            "timing_ms": {
                "nemotron_encode_total_ms": round(enc_ms, 2),
                "talkover_9b_pass_ms": res_talk["pass_ms"],
                "listen_clean_ear_pass_ms": res_listen["pass_ms"],
            },
            "thresholds": {"act_th": act_th, "yld_th": yld_th, "per_action_th": th_by_act},
            "summary": {
                "listen": {"action": l_act, "target": l_ptr, "trigger_frame": l_f, "trigger_ms": l_f * 80 if l_f is not None else None},
                "pure_0token": {"action": t_act, "target": t_ptr, "trigger_frame": t_f, "trigger_ms": t_f * 80 if t_f is not None else None, "arbiter": arb_0t},
                "dual_row": {"action": dr_act, "target": dr_ptr, "trigger_frame": dr_f, "trigger_ms": dr_f * 80 if dr_f is not None else None, "row1_calls": dr_calls, "row1_traces": row1_traces, "arbiter": arb_dr},
                "yield": {"fired": y_max >= yld_th, "max_prob": round(float(y_max), 4), "first_frame": y_first, "first_ms": y_first * 80 if y_first is not None else None},
                "arg_delta": arg_delta_out,
                "model_reply": model_reply,
            },
            "slot_order": ["NEW", "AMBIG"] + [slot_to_tid[k] for k in sorted(slot_to_tid.keys())],
            "frames": frames_out,
        }


def _format_ptr_dict(ptr_p: torch.Tensor, slot_to_tid: dict[int, str]) -> dict[str, float]:
    out = {
        "NEW": round(float(ptr_p[PTR_NEW].item()), 4),
        "AMBIG": round(float(ptr_p[PTR_AMBIG].item()), 4),
    }
    for slot_idx in sorted(slot_to_tid.keys()):
        if slot_idx < ptr_p.shape[0]:
            out[slot_to_tid[slot_idx]] = round(float(ptr_p[slot_idx].item()), 4)
    return out


def _parse_json_array_after_open_bracket(raw_after_bracket: str) -> list[dict[str, Any]]:
    """Parse JSON array from model output generated right after a prefilled '['."""
    txt = "[" + (raw_after_bracket or "").strip()
    txt = re.sub(r"```(?:json)?", "", txt, flags=re.I).strip()
    # Extract first balanced JSON array
    depth = 0
    in_str = False
    esc = False
    end_idx = -1
    for i, ch in enumerate(txt):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end_idx = i
                    break
    if end_idx >= 0:
        txt = txt[: end_idx + 1]
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict) and x.get("tool")]
    except Exception:
        pass
    return []


OPEN_WORLD_PLANNER_SYS = (
    "<|im_start|>system\n"
    "你是实时工具调度规划器。根据“用户语音需求”和“当前工单列表”，只输出需要【新建】或【更新参数】的工具调用 JSON 数组"
    "（禁止输出解释或 markdown，没有需要调用的工具就输出 []）。\n\n"
    "可用工具目录：\n"
    "- check_weather (T0 实时查天气): {\"city\": \"城市\", \"date\": \"今天/明天/后天\"}\n"
    "- web_search (T0 实时搜信息/查硬件显卡显存参数规格/百科/新闻): {\"query\": \"精准检索关键词\"}\n"
    "- search_flights (T0 查航班): {\"origin\": \"出发地\", \"destination\": \"目的地\", \"date\": \"日期\"}\n"
    "- book_flight (T2 仅当明确说“订/买/预定航班或机票”时): {\"origin\": \"出发地\", \"destination\": \"目的地\", \"date\": \"日期\", \"dep_time\": \"如08:00\"}\n"
    "- check_stock (T0 仅当明确说“查股票/股价/市值/行情”时): {\"symbol\": \"股票代码如NVDA/AAPL\"}\n"
    "- navigate_route (T0 导航): {\"destination\": \"目的地\"}\n"
    "- set_ac (T1 家用空调): {\"room\": \"房间\", \"temp_c\": 24}\n"
    "- zone_climate_control (T1 座舱空调): {\"driver_temp_c\": 22, \"passenger_temp_c\": 24, \"fan_speed\": 2}\n"
    "- control_lights (T1 灯光): {\"room\": \"房间\", \"state\": \"on/off\"}\n"
    "- set_reminder (T1 设提醒): {\"title\": \"事项\", \"minutes\": 15}\n"
    "- book_restaurant (T1 订餐厅): {\"restaurant\": \"餐厅\", \"guests\": 4, \"time\": \"19:30\"}\n"
    "- send_email (T2 仅当用户明确说“发邮件”且有收件人时): {\"to\": \"收件人\", \"subject\": \"主题\", \"body\": \"内容\"}\n"
    "- bank_transfer (T2 仅当用户明确说“转账/汇款”时): {\"recipient\": \"收款人\", \"amount\": 1000}\n\n"
    "严格规则：\n"
    "1. 查芯片/显卡/显存/规格/型号/资料（如 A100、H100、RTX、Qwen 等）必须用 web_search，严禁误用 check_stock！\n"
    "2. 用户仅说明用途或背景（如“用于商业招标会讨论/开会参考”）、没有明确下达发邮件或操作指令时，输出 []，严禁脑补 send_email！\n"
    "3. 一句话有多个明确需求时输出多个对象；同时说“查航班”和“订几点航班”时分别输出 search_flights 和 book_flight。\n"
    "4. 已有完全相同工单不重复输出；纯闲聊或追问已有结果时输出 []。\n"
    "5. 输出严格形如 [{\"tool\":\"web_search\",\"args\":{\"query\":\"NVIDIA A100 显存 规格\"}}]。\n"
    "<|im_end|>\n"
)


# ---------------------------------------------------------------------------
# Live 80ms Streaming WebSocket Session (Real-Time Mic -> A100 BatchedThinker)
# ---------------------------------------------------------------------------
class LiveDuplexSession:
    def __init__(self, engine: PA9BLiveEngine):
        self.engine = engine
        self.live_enc = Causal80msLiveEncoder(engine.nemotron, engine.device)
        self.tasks: list[dict] = []
        self.trusted_cred: Optional[dict] = None
        self.lang = "zh"
        self.assistant_text = ""
        self.speaking = False
        self.auto_reply = True
        self.auto_exec_tools = True
        self.auto_announce_results = True
        self.auto_spawn_tools = True
        self.free_mode = True
        self.verify_mode = "dual_row"
        self.act_th = engine.act_th
        self.yld_th = engine.yld_th
        self.th_by_act = dict(engine.th_by_act)
        self.reset_state(BUILTIN_PRESETS[0]["tasks"], lang="zh", assistant_text=BUILTIN_PRESETS[0]["assistant_speech"], free_mode=True)

    @torch.inference_mode()
    def reset_state(
        self,
        tasks: list[dict],
        *,
        lang: str = "zh",
        assistant_text: str = "",
        trusted_cred: Optional[dict] = None,
        speaking: bool = False,
        verify_mode: str = "dual_row",
        auto_reply: bool = True,
        auto_exec_tools: bool = True,
        auto_announce_results: bool = True,
        auto_spawn_tools: bool = True,
        free_mode: Optional[bool] = None,
        act_th: Optional[float] = None,
        yld_th: Optional[float] = None,
    ) -> dict[str, Any]:
        self.tasks = [dict(t) for t in tasks]
        self.trusted_cred = trusted_cred
        self.lang = lang
        self.assistant_text = assistant_text
        self.speaking = speaking
        self.auto_reply = bool(auto_reply)
        self.auto_exec_tools = bool(auto_exec_tools)
        self.auto_announce_results = bool(auto_announce_results)
        self.auto_spawn_tools = bool(auto_spawn_tools)
        self.free_mode = bool(free_mode) if free_mode is not None else (len(self.tasks) == 0)
        self.verify_mode = verify_mode
        if act_th is not None:
            self.act_th = float(act_th)
            self.th_by_act = {a: float(act_th) for a in ("HOLD", "PREPARE", "COMMIT", "SUPERSEDE", "CANCEL")}
        else:
            self.act_th = self.engine.act_th
            self.th_by_act = dict(self.engine.th_by_act)
        if yld_th is not None:
            self.yld_th = float(yld_th)
        else:
            self.yld_th = self.engine.yld_th

        self.live_enc.reset()
        self.arb = self.engine._build_arbiter(self.tasks, self.trusted_cred)
        self.frame_idx = 0
        self.speak_start_frame = 0
        self.yielded = False
        self.fired_action = False
        self.veto_until = 0
        self.armed = True
        self.arm_reason = "RISING_EDGE"
        self.last_dispatch_frame = 0
        self.new_speech_since_dispatch = 0
        self.post_speech_pause = 0
        self.scout_deadline: Optional[int] = None
        self.row1_calls = 0
        self.feats_history: list[torch.Tensor] = []
        self.preroll_feats: list[torch.Tensor] = []
        self.utt_feats: list[torch.Tensor] = []
        self.speech_frames = 0
        self.silent_frames = 0
        self.plan_cursor = 0
        self.clause_speech_frames = 0
        self.clause_silent_frames = 0
        self.turn_count = 0
        self.turn_spawned_count = 0
        self.turn_speech_summaries: list[str] = []
        self.awaiting_turn_summary = False
        self.r1_queue: list[dict[str, Any]] = []
        self.r1_active: Optional[dict[str, Any]] = None
        self.r1_job_seq = 0
        self.pending_tts_replies: list[dict[str, Any]] = []
        self.pending_tool_execs: list[dict[str, Any]] = []
        self.kv_inject_queue: list[dict[str, Any]] = []
        self.kv_events_log: list[dict[str, Any]] = []
        self.kv_event_seq = 0
        self.kv_injected_tokens = 0
        self.task_results: dict[str, str] = {}
        self.task_exec_meta: dict[str, dict[str, Any]] = {}
        self.last_pcm_ts: float = 0.0
        self.end_id = int(self.engine.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.eos_id = int(self.engine.tokenizer.eos_token_id)
        self.asst_prefix = self.engine.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

        rep = f"<|im_start|>assistant\n{assistant_text}" if assistant_text else (
            "<|im_start|>assistant\n好的，我正在处理您的后台请求，请稍候。"
            if lang != "en"
            else "<|im_start|>assistant\nSure, I am working on your background tasks right now."
        )
        self.rep_toks = self.engine.tokenizer.encode(rep, add_special_tokens=False)
        self.rep_cursor = 0

        has_auth_tid = trusted_cred["task_id"] if trusted_cred else None
        K_max = max(2, len(self.tasks))
        self.K_max = K_max
        desc_emb, self.stage_ids, self.tier_ids, self.flags, self.tmask, tid_to_slot = build_task_tensors(
            self.tasks, 1, K_max, self.engine.embed_fn, self.engine.tokenizer, self.engine.device, self.engine.hidden, has_auth_tid=has_auth_tid
        )
        self.slot_to_tid = {v: k for k, v in tid_to_slot.items()}
        self.tid_to_slot_idx = {k: v - 2 for k, v in tid_to_slot.items() if v >= 2}
        self.desc_emb = desc_emb
        self.ctx_slots = torch.zeros((1, 1, K_max, self.engine.hidden), device=self.engine.device, dtype=torch.bfloat16)

        with self.engine.lock:
            self.engine.bt.reset_row(0)
            self.engine.bt.reset_row(1)
            self.engine.fusion_wrapper.delta_buf.zero_()
            self.tx_kv = self.engine.tx_head.init_streaming_cache(1, self.engine.device, torch.bfloat16)

            self.prefix_tokens = 0
            self.prefix_text = ""
            self.prefill_ms = 0.0
            if self.engine.use_kv_prefill and self.tasks:
                spec = format_task_prefix(self.tasks, self.engine.tokenizer, has_auth_tid=has_auth_tid, max_tasks=K_max)
                self.prefix_tokens = len(spec.token_ids)
                self.prefix_text = spec.text
                self.spec = spec
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                h_pre_list = []
                for tid_tok in spec.token_ids:
                    _, _, _, _, phids = self.engine.bt.step(
                        [{"row": 0, "token": tid_tok, "yield_in": False, "user": None, "closed": False, "bias": 0.0}],
                        n_rows=1,
                    )
                    h_pre_list.append(phids[0].view(1, 1, self.engine.hidden).to(torch.bfloat16))
                torch.cuda.synchronize()
                self.prefill_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
                h_pre = torch.cat(h_pre_list, dim=1)
                self.ctx_slots.zero_()
                for k_idx, (s_k, e_k) in enumerate(spec.slot_spans[:K_max]):
                    if e_k > s_k:
                        self.ctx_slots[:, 0, k_idx, :] = h_pre[:, s_k:e_k, :].mean(dim=1)
                self.s_vec, self.k_vec = self.engine.task_encoder(self.ctx_slots, self.stage_ids, self.tier_ids, self.flags, self.tmask)
                self.s_for_adapter = torch.zeros_like(self.s_vec)
            else:
                self.spec = None
                self.s_vec, self.k_vec = self.engine.task_encoder(desc_emb, self.stage_ids, self.tier_ids, self.flags, self.tmask)
                self.s_for_adapter = self.s_vec

        return {
            "type": "session_ready",
            "free_mode": self.free_mode,
            "auto_spawn_tools": self.auto_spawn_tools,
            "prefix_tokens": self.prefix_tokens,
            "prefix_text": self.prefix_text,
            "prefill_ms": self.prefill_ms,
            "speaking": self.speaking,
            "verify_mode": self.verify_mode,
            "slot_order": ["NEW", "AMBIG"] + [self.slot_to_tid[k] for k in sorted(self.slot_to_tid.keys())],
            "tasks": self._tasks_snapshot(),
            "thresholds": {"act_th": self.act_th, "yld_th": self.yld_th, "per_action_th": self.th_by_act},
        }

    def _tasks_snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "task_id": tr.task_id,
                "tool_name": tr.tool_name,
                "tier": tr.tier.value,
                "epoch": tr.epoch,
                "stage": tr.stage.value,
                "args": tr.args,
                "human_owned": tr.human_owned,
                "result": self.task_results.get(tr.task_id, ""),
                "exec_mode": "LIVE_API" if is_real_tool(tr.tool_name) else "MOCK",
                "exec_meta": self.task_exec_meta.get(tr.task_id),
            }
            for tr in self.arb.tasks.values()
        ]

    def _build_r1_context_prefix(self) -> str:
        """Compact live system context (current [TASKS] + recent streamed [TOOL_RES]/[TASK_EVT]) for Row 1."""
        lines = ["<|im_start|>system\n当前活跃后台任务与已执行的查询/控制结果（请直接基于最新结果回答和写参）：\n"]
        for idx, tr in enumerate(self.arb.tasks.values()):
            arg_s = " ".join(f"{k}={v}" for k, v in (tr.args or {}).items())
            res_s = self.task_results.get(tr.task_id, "")
            extra = f" | 最新结果: {res_s}" if res_s else ""
            lines.append(f"- {tr.task_id} {tr.tool_name} ({tr.tier.value}, {tr.stage.value}, ep={tr.epoch}) {arg_s}{extra}\n")
        if self.kv_events_log:
            lines.append("最近流式灌注事件：\n")
            for ev in self.kv_events_log[-6:]:
                lines.append(f"- [{ev['kind']}] {ev['summary']}\n")
        lines.append("<|im_end|>\n")
        return "".join(lines)

    @torch.inference_mode()
    def _apply_kv_event_locked(self, evt: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Incrementally append a [TOOL_RES] / [TASK_EVT] block into Row-0 live KV + refresh TaskTableEncoder."""
        kind = str(evt.get("kind", "TASK_EVT"))
        tid = str(evt.get("task_id", "")).strip()
        tr = self.arb.tasks.get(tid)
        tool_name = str(evt.get("tool_name") or (tr.tool_name if tr else "external_query"))
        tier_s = tr.tier.value if tr else "T0"
        stage_s = str(evt.get("stage") or (tr.stage.value if tr else "COMPLETED"))
        epoch_v = int(evt.get("epoch") or (tr.epoch if tr else 1))
        slot_idx = self.tid_to_slot_idx.get(tid, -1)
        slot_tag = f"#{slot_idx}" if slot_idx >= 0 else "#ext"
        body = str(evt.get("body", "")).strip()
        summary = f"{tid or tool_name} {tool_name} {stage_s} ep={epoch_v} {body}".strip()
        raw_block = f"<|im_start|>system\n[{kind}] {slot_tag} {tool_name} {tier_s} {stage_s} ep={epoch_v} {body}\n<|im_end|>\n"
        ids = self.engine.tokenizer.encode(raw_block, add_special_tokens=False)
        if not ids:
            return None
        cur_pos = self.prefix_tokens + self.frame_idx + self.kv_injected_tokens
        if cur_pos + len(ids) >= 995:
            return None

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.engine.fusion_wrapper.delta_buf[0].zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = self.engine.embed_fn(torch.tensor([ids], dtype=torch.long, device=self.engine.device)).to(torch.bfloat16)
            method = "prefill_chunk"
            try:
                out_pre = self.engine.bt.prefill(0, emb, first=False)
            except Exception:
                method = "step_fallback"
                out_pre = None
                for tok_i in ids:
                    self.engine.bt.step(
                        [{"row": 0, "token": tok_i, "yield_in": False, "user": None, "closed": False, "bias": 0.0}],
                        n_rows=1,
                    )
            # Hot-refresh TaskTableEncoder slot vector + stage_ids so 0-Token head sees updated state on next 80ms frame!
            if slot_idx >= 0 and slot_idx < self.K_max:
                if isinstance(out_pre, torch.Tensor) and out_pre.ndim == 3 and out_pre.shape[-1] == self.engine.hidden:
                    slot_h = out_pre[:, :, :].mean(dim=1).to(torch.bfloat16)
                else:
                    slot_h = self.engine.causal.model(inputs_embeds=emb, use_cache=False).last_hidden_state.mean(dim=1).to(torch.bfloat16)
                self.ctx_slots[:, 0, slot_idx, :] = slot_h
                has_auth_tid = self.trusted_cred["task_id"] if self.trusted_cred else None
                _, self.stage_ids, self.tier_ids, self.flags, self.tmask, _ = build_task_tensors(
                    self.tasks, 1, self.K_max, self.engine.embed_fn, self.engine.tokenizer, self.engine.device, self.engine.hidden, has_auth_tid=has_auth_tid
                )
                if self.engine.use_kv_prefill:
                    self.s_vec, self.k_vec = self.engine.task_encoder(self.ctx_slots, self.stage_ids, self.tier_ids, self.flags, self.tmask)
        torch.cuda.synchronize()
        inject_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.kv_event_seq += 1
        self.kv_injected_tokens += len(ids)
        rec = {
            "event_id": self.kv_event_seq,
            "t_frame": self.frame_idx,
            "t_ms": self.frame_idx * 80,
            "kind": kind,
            "task_id": tid or tool_name,
            "tool_name": tool_name,
            "stage": stage_s,
            "epoch": epoch_v,
            "summary": summary,
            "raw_block": raw_block,
            "tokens": len(ids),
            "inject_ms": inject_ms,
            "method": method,
            "exec_mode": evt.get("exec_mode"),
            "provider": evt.get("provider"),
            "exec_elapsed_ms": evt.get("exec_elapsed_ms"),
            "total_kv_pos": self.prefix_tokens + self.frame_idx + self.kv_injected_tokens,
            "total_injected_events": self.kv_event_seq,
            "total_injected_tokens": self.kv_injected_tokens,
        }
        self.kv_events_log.append(rec)
        return {"type": "kv_injected", **rec, "tasks_snapshot": self._tasks_snapshot()}

    def update_task_args(self, task_id: str, args_override: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """Update args for a task in-place (used by inline UI tool runs) and return current task dict."""
        tid = task_id.strip()
        tr = self.arb.tasks.get(tid)
        if tr is None:
            return None
        if isinstance(args_override, dict) and args_override:
            changed = {k: v for k, v in args_override.items() if tr.args.get(k) != v}
            if changed:
                tr.args.update(changed)
                tr.epoch += 1
                for td in self.tasks:
                    if td["task_id"] == tid and isinstance(td.get("args"), dict):
                        td["args"].update(changed)
                        td["epoch"] = tr.epoch
        return {
            "task_id": tr.task_id,
            "tool_name": tr.tool_name,
            "tier": tr.tier.value,
            "epoch": tr.epoch,
            "stage": tr.stage.value,
            "args": dict(tr.args),
        }

    @torch.inference_mode()
    def inject_external_result(
        self,
        *,
        task_id: str,
        tool_name: str,
        result_text: str,
        stage: str = "COMPLETED",
        preserve_epoch: bool = False,
        exec_meta: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Stream an external query/tool execution result straight into Row-0 live KV & task ledger."""
        tid = task_id.strip()
        if tid in self.arb.tasks:
            tr = self.arb.tasks[tid]
            if not preserve_epoch:
                tr.epoch += 1
            if stage in ("COMPLETED", "INFLIGHT", "HELD", "DRAFT", "CANCELED"):
                try:
                    tr.stage = TaskStage(stage)
                except Exception:
                    pass
            tool_name = tool_name or tr.tool_name
        if tid:
            self.task_results[tid] = result_text.strip()
            if exec_meta is not None:
                self.task_exec_meta[tid] = {
                    "status": "DONE" if exec_meta.get("ok", True) else "ERROR",
                    "mode": exec_meta.get("mode", "LIVE_API" if is_real_tool(tool_name) else "MOCK"),
                    "provider": exec_meta.get("provider", ""),
                    "elapsed_ms": exec_meta.get("elapsed_ms"),
                    "epoch": exec_meta.get("epoch", self.arb.tasks[tid].epoch if tid in self.arb.tasks else 1),
                    "details": exec_meta.get("details"),
                }
            for td in self.tasks:
                if td["task_id"] == tid:
                    td["stage"] = stage
                    td["result"] = result_text.strip()
        with self.engine.lock:
            return self._apply_kv_event_locked({
                "kind": "TOOL_RES",
                "task_id": tid,
                "tool_name": tool_name,
                "stage": stage,
                "epoch": self.arb.tasks[tid].epoch if tid in self.arb.tasks else 1,
                "exec_mode": (exec_meta or {}).get("mode") or ("LIVE_API" if is_real_tool(tool_name) else "MANUAL"),
                "provider": (exec_meta or {}).get("provider", "manual"),
                "exec_elapsed_ms": (exec_meta or {}).get("elapsed_ms"),
                "body": f"result={result_text.strip()[:240]}",
            })

    def _next_task_id(self, tool_name: str) -> str:
        pfx = tool_id_prefix(tool_name)
        idx = 1
        while f"{pfx}{idx}" in self.arb.tasks:
            idx += 1
        return f"{pfx}{idx}"

    def _rebuild_task_encoder_tensors_locked(self) -> None:
        """Dynamically resize TaskTableEncoder slot tensors whenever a brand-new task is spawned."""
        new_k = max(2, len(self.tasks))
        old_ctx = self.ctx_slots
        old_k = int(old_ctx.shape[2])
        has_auth_tid = self.trusted_cred["task_id"] if self.trusted_cred else None
        desc_emb, self.stage_ids, self.tier_ids, self.flags, self.tmask, tid_to_slot = build_task_tensors(
            self.tasks, 1, new_k, self.engine.embed_fn, self.engine.tokenizer, self.engine.device, self.engine.hidden, has_auth_tid=has_auth_tid
        )
        self.K_max = new_k
        self.slot_to_tid = {v: k for k, v in tid_to_slot.items()}
        self.tid_to_slot_idx = {k: v - 2 for k, v in tid_to_slot.items() if v >= 2}
        self.desc_emb = desc_emb
        if new_k != old_k:
            new_ctx = torch.zeros((1, 1, new_k, self.engine.hidden), device=self.engine.device, dtype=torch.bfloat16)
            copy_k = min(old_k, new_k)
            new_ctx[:, :, :copy_k, :] = old_ctx[:, :, :copy_k, :]
            self.ctx_slots = new_ctx
        # Seed any zero-initialized slot with desc_emb until [TASK_NEW] KV prefill refreshes it
        for s_i in range(len(self.tasks)):
            if float(self.ctx_slots[0, 0, s_i].abs().sum().item()) == 0.0:
                self.ctx_slots[:, 0, s_i, :] = desc_emb[:, 0, s_i, :]
        src = self.ctx_slots if self.engine.use_kv_prefill else desc_emb
        self.s_vec, self.k_vec = self.engine.task_encoder(src, self.stage_ids, self.tier_ids, self.flags, self.tmask)
        if not self.engine.use_kv_prefill:
            self.s_for_adapter = self.s_vec

    def dynamic_upsert_planned_tasks_locked(self, planned: list[dict[str, Any]], clause_text: str) -> dict[str, Any]:
        """Dynamically spawn or update tasks extracted from open-world speech & sync into Arbiter + Row-0 KV."""
        alias_map = {
            "get_weather": "check_weather",
            "weather": "check_weather",
            "search_web": "web_search",
            "search_info": "web_search",
            "search_news": "web_search",
            "flight_search": "search_flights",
            "flight_book": "book_flight",
        }
        spawned: list[dict[str, Any]] = []
        updated: list[dict[str, Any]] = []
        for item in planned:
            raw_tn = str(item.get("tool") or item.get("tool_name") or "").strip()
            if not raw_tn:
                continue
            tn = alias_map.get(raw_tn.lower(), raw_tn)
            args = item.get("args") if isinstance(item.get("args"), dict) else {}
            args = {str(k): v for k, v in args.items() if v is not None and str(v).strip() != ""}

            # Look for existing non-canceled task of same tool_name
            existing = next(
                (tr for tr in self.arb.tasks.values() if tr.tool_name == tn and tr.stage != TaskStage.CANCELED),
                None,
            )
            if existing is not None:
                # Check if args changed meaningfully
                diff = {k: v for k, v in args.items() if existing.args.get(k) != v}
                if not diff:
                    continue
                existing.args.update(diff)
                existing.epoch += 1
                for td in self.tasks:
                    if td["task_id"] == existing.task_id and isinstance(td.get("args"), dict):
                        td["args"].update(diff)
                        td["epoch"] = existing.epoch
                updated.append({"task_id": existing.task_id, "tool_name": tn, "tier": existing.tier.value, "epoch": existing.epoch, "args": dict(existing.args), "diff": diff})
                delta_s = " ".join(f"{k}={v}" for k, v in diff.items())
                self.kv_inject_queue.append({
                    "kind": "TASK_EVT",
                    "task_id": existing.task_id,
                    "tool_name": tn,
                    "stage": existing.stage.value,
                    "epoch": existing.epoch,
                    "body": f"{delta_s} status=UPDATED_FROM_SPEECH",
                })
                if self.auto_exec_tools and existing.tier != RiskTier.T2_IRREVERSIBLE:
                    self.pending_tool_execs.append({
                        "kind": "run",
                        "task_id": existing.task_id,
                        "tool_name": tn,
                        "args": dict(existing.args),
                        "epoch": existing.epoch,
                        "action": "SUPERSEDE",
                        "reason": "OPEN_WORLD_UPDATE",
                        "suppress_announce": True,
                    })
                continue

            # Spawn brand-new task dynamically!
            tid = self._next_task_id(tn)
            tier_s = default_tool_tier(tn)
            stage_s = "DRAFT" if tier_s == "T2" else "INFLIGHT"
            t_dict = {
                "task_id": tid,
                "tool_name": tn,
                "tier": tier_s,
                "epoch": 1,
                "stage": stage_s,
                "args": dict(args),
                "args_complete": True,
            }
            self.tasks.append(t_dict)
            self.arb.tool_registry[tn] = {"tier": tier_s, "required_fields": list(args.keys())}
            self.arb.register_initial_task(
                TaskRecord(
                    tid, tn, RiskTier(tier_s), 1, TaskStage(stage_s),
                    dict(args), tuple(args.keys()), True, human_owned=False,
                )
            )
            spawned.append(t_dict)
            arg_s = " ".join(f"{k}={v}" for k, v in args.items())
            self.kv_inject_queue.append({
                "kind": "TASK_NEW",
                "task_id": tid,
                "tool_name": tn,
                "stage": stage_s,
                "epoch": 1,
                "body": f"{arg_s} status={'AWAITING_T2_AUTH' if tier_s == 'T2' else 'SPAWNED_INFLIGHT'}".strip(),
            })
            if self.auto_exec_tools and tier_s != "T2":
                self.pending_tool_execs.append({
                    "kind": "run",
                    "task_id": tid,
                    "tool_name": tn,
                    "args": dict(args),
                    "epoch": 1,
                    "action": "SPAWN",
                    "reason": "OPEN_WORLD_SPAWN",
                    "suppress_announce": True,
                })

        if spawned or updated:
            self._rebuild_task_encoder_tensors_locked()
        return {"spawned": spawned, "updated": updated, "clause_text": clause_text}

    def enqueue_turn_summary_reply(self) -> bool:
        """Queue ONE cohesive Row-1 spoken summary covering all newly executed tasks & results."""
        if self.speaking:
            return False
        if any(j["kind"] == "turn_summary_reply" for j in self.r1_queue):
            return False
        self.awaiting_turn_summary = False
        self.turn_spawned_count = 0
        summaries = list(self.turn_speech_summaries[-5:])
        self.turn_speech_summaries = []
        self._enqueue_r1_job(
            {
                "kind": "turn_summary_reply",
                "stage": "turn_summary_reply",
                "user_summaries": summaries,
                "max_tokens": 160,
            },
            high_priority=False,
        )
        return True

    def enqueue_tool_result_announce(self, task_id: str, tool_name: str, summary: str, mode: str) -> bool:
        """Queue a concise Row-1 spoken readout of a freshly arrived query result."""
        if self.speaking:
            return False
        if any(j["kind"] == "tool_result_reply" and j.get("task_id") == task_id for j in self.r1_queue):
            return False
        self._enqueue_r1_job(
            {
                "kind": "tool_result_reply",
                "stage": "tool_result_reply",
                "task_id": task_id,
                "tool_name": tool_name,
                "summary": summary,
                "mode": mode,
                "max_tokens": 56,
            },
            high_priority=False,
        )
        return True

    @torch.inference_mode()
    def flush_r1_if_idle(self) -> list[dict[str, Any]]:
        """When mic is not actively streaming PCM, drive Row-1 directly to finish pending tool announcements."""
        if (time.perf_counter() - self.last_pcm_ts) < 0.35:
            return []
        packets: list[dict[str, Any]] = []
        with self.engine.lock:
            if (time.perf_counter() - self.last_pcm_ts) < 0.35:
                return []
            if self.r1_active is None and self.r1_queue:
                nxt_job = self.r1_queue.pop(0)
                self._begin_r1_prefill(nxt_job)
                self.r1_active = nxt_job
            steps = 0
            while self.r1_active is not None and steps < 72:
                _, _, _, _, hids = self.engine.bt.step(
                    [{"row": 1, "token": self.r1_active["cur_tok"], "yield_in": False, "user": None, "closed": False, "bias": 0.0}],
                    n_rows=2,
                )
                self._step_r1_token(hids[1], packets)
                steps += 1
            torch.cuda.synchronize()
        return packets

    def set_speaking(self, speaking: bool) -> dict[str, Any]:
        prev = self.speaking
        self.speaking = bool(speaking)
        if self.speaking:
            self.yielded = False
            self.speak_start_frame = self.frame_idx
            self.rep_cursor = 0
        return {"type": "speaking_state", "speaking": self.speaking, "prev_speaking": prev, "t_frame": self.frame_idx}

    def update_thresholds(
        self,
        *,
        act_th: Optional[float] = None,
        yld_th: Optional[float] = None,
        per_action_th: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        before = {"act_th": self.act_th, "yld_th": self.yld_th, "per_action_th": dict(self.th_by_act)}
        if act_th is not None:
            self.act_th = float(act_th)
            self.th_by_act = {a: float(act_th) for a in ("HOLD", "PREPARE", "COMMIT", "SUPERSEDE", "CANCEL")}
        if isinstance(per_action_th, dict):
            for a, v in per_action_th.items():
                if a in self.th_by_act:
                    self.th_by_act[a] = float(v)
        if yld_th is not None:
            self.yld_th = float(yld_th)
        after = {"act_th": self.act_th, "yld_th": self.yld_th, "per_action_th": dict(self.th_by_act)}
        return {"type": "thresholds_updated", "before": before, "after": after, "t_frame": self.frame_idx}

    @torch.inference_mode()
    def _run_row1_clean_ear_at_now(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Strictly causal Row-1 Clean-Ear pass over ONLY past/current frames u[0..t_now] (0 future frames!)."""
        # Cap clean-ear span to most recent 100 frames (8.0s) so latency stays ~80ms even in long live sessions
        recent = self.feats_history[-100:]
        feats_t = torch.stack(recent, dim=0)  # [T_sub, 1024]
        has_auth_tid = self.trusted_cred["task_id"] if self.trusted_cred else None
        out = self.engine._run_full_pass(
            feats_t, self.tasks, speaking=False, sp_start=0, lang=self.lang, assistant_text="", has_auth_tid=has_auth_tid
        )
        return out["act_probs"][-1], out["ptr_probs"][-1], float(out["pass_ms"])

    def _enqueue_r1_job(self, job: dict[str, Any], *, high_priority: bool = False) -> None:
        self.r1_job_seq += 1
        job["job_id"] = self.r1_job_seq
        job["queued_at"] = time.perf_counter()
        if high_priority:
            # Put incremental tool arg-delta jobs ahead of background speech_reply jobs
            idx = next((i for i, j in enumerate(self.r1_queue) if j["kind"] == "speech_reply"), len(self.r1_queue))
            self.r1_queue.insert(idx, job)
        else:
            self.r1_queue.append(job)

    def request_manual_reply(self) -> bool:
        """Non-blocking request to generate a 9B reply on Row 1 while Row 0 keeps listening."""
        src = self.utt_feats if len(self.utt_feats) >= 4 else self.feats_history[-160:]
        if not src:
            return False
        rfeats = torch.stack(src[-200:], dim=0)
        self.utt_feats = []
        self.speech_frames = 0
        self.silent_frames = 0
        self._enqueue_r1_job({"kind": "speech_reply", "stage": "speech_reply", "feats": rfeats, "max_tokens": 56})
        return True

    @torch.inference_mode()
    def _begin_r1_prefill(self, job: dict[str, Any]) -> None:
        """Prefill Row 1 ONLY (leaves Row 0 static KV/recurrent state 100% untouched!)."""
        stage = job["stage"]
        self.engine.bt.reset_row(1)
        if getattr(self.engine.bt, "audio_yield_history", None) is not None:
            self.engine.bt.audio_yield_history[1] = None
        self.engine.fusion_wrapper.delta_buf[1].zero_()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx_prefix_txt = self._build_r1_context_prefix()
            if stage in ("reply_for_arg", "speech_reply"):
                feats_use = job["feats"][-360:].to(self.engine.device).float()
                T = int(feats_use.shape[0])
                in_ids = torch.full((1, T), self.engine.pad_id, dtype=torch.long, device=self.engine.device)
                closed = torch.ones((1, T), dtype=torch.bool, device=self.engine.device)
                e_listen = self.engine.embed_fn(in_ids).to(torch.bfloat16)
                u_proj = self.engine.duplex.thinker.audio_proj(feats_use.unsqueeze(0)).to(torch.bfloat16)
                fused_listen, _ = self.engine.raw_fusion(e_listen, u_proj, closed, history=None)
                sys_ids = self.engine.tokenizer.encode(ctx_prefix_txt, add_special_tokens=False)
                parts = []
                if sys_ids:
                    parts.append(self.engine.embed_fn(torch.tensor([sys_ids], dtype=torch.long, device=self.engine.device)).to(torch.bfloat16))
                parts.append(fused_listen)
                if len(self.asst_prefix) > 1:
                    parts.append(self.engine.embed_fn(
                        torch.tensor([self.asst_prefix[:-1]], dtype=torch.long, device=self.engine.device)
                    ).to(torch.bfloat16))
                prefill_emb = torch.cat(parts, dim=1)
                last_tok = int(self.asst_prefix[-1])
            elif stage == "plan_understand":
                # Feed PURE audio to AmphionLive-1.0-9B (no meta-instruction prompt that could leak words like "航班/复述"!)
                feats_use = job["feats"][-120:].to(self.engine.device).float()
                T = int(feats_use.shape[0])
                in_ids = torch.full((1, T), self.engine.pad_id, dtype=torch.long, device=self.engine.device)
                closed = torch.ones((1, T), dtype=torch.bool, device=self.engine.device)
                e_listen = self.engine.embed_fn(in_ids).to(torch.bfloat16)
                u_proj = self.engine.duplex.thinker.audio_proj(feats_use.unsqueeze(0)).to(torch.bfloat16)
                fused_listen, _ = self.engine.raw_fusion(e_listen, u_proj, closed, history=None)
                parts = [fused_listen]
                if len(self.asst_prefix) > 1:
                    parts.append(self.engine.embed_fn(
                        torch.tensor([self.asst_prefix[:-1]], dtype=torch.long, device=self.engine.device)
                    ).to(torch.bfloat16))
                prefill_emb = torch.cat(parts, dim=1)
                last_tok = int(self.asst_prefix[-1])
            elif stage == "plan_tools_json":
                cur_tasks_str = (
                    "；".join(
                        f"{tr.task_id}:{tr.tool_name}({tr.stage.value},{json.dumps(tr.args, ensure_ascii=False)})"
                        for tr in self.arb.tasks.values()
                    )
                    or "（空）"
                )
                ctx = (
                    f"{OPEN_WORLD_PLANNER_SYS}"
                    f"<|im_start|>user\n当前工单列表：{cur_tasks_str}\n用户语音需求：{job['clause_text']}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think></think>["
                )
                cids = self.engine.tokenizer.encode(ctx, add_special_tokens=False)
                prefill_emb = self.engine.embed_fn(
                    torch.tensor([cids[:-1]], dtype=torch.long, device=self.engine.device)
                ).to(torch.bfloat16)
                last_tok = int(cids[-1])
            elif stage == "turn_summary_reply":
                task_lines = []
                for idx_t, tr in enumerate(self.arb.tasks.values(), 1):
                    arg_s = ", ".join(f"{k}={v}" for k, v in (tr.args or {}).items())
                    res_s = self.task_results.get(tr.task_id, "")
                    if tr.stage == TaskStage.DRAFT and tr.tier == RiskTier.T2_IRREVERSIBLE:
                        task_lines.append(f"{idx_t}. {tr.task_id}({tr.tool_name}, {arg_s}): [T2高危草稿，尚未提交，需用户确认]")
                    elif res_s:
                        task_lines.append(f"{idx_t}. {tr.task_id}({tr.tool_name}, {arg_s}): {res_s}")
                    else:
                        task_lines.append(f"{idx_t}. {tr.task_id}({tr.tool_name}, {arg_s}): 状态={tr.stage.value}")
                items_blk = "\n".join(task_lines) or "（无活跃工单）"
                ctx = (
                    "<|im_start|>system\n"
                    "你是全双工语音助手。请严格且仅依据下方每一项工具的真实返回结果，用自然、简洁的中文口语逐项汇总汇报给用户。"
                    "要求：1) 每一项都要提到，不可遗漏；2) 严禁编造任何未出现在结果中的温度、价格或参数；3) 有 T2 高危草稿时顺带提醒待确认；4) 不要输出列表符号或技术术语。\n"
                    "<|im_end|>\n"
                    f"<|im_start|>user\n请把以下 {len(task_lines)} 项已处理结果用口语汇总告诉我：\n{items_blk}<|im_end|>\n"
                    "<|im_start|>assistant\n<think></think>"
                )
                cids = self.engine.tokenizer.encode(ctx, add_special_tokens=False)
                prefill_emb = self.engine.embed_fn(
                    torch.tensor([cids[:-1]], dtype=torch.long, device=self.engine.device)
                ).to(torch.bfloat16)
                last_tok = int(cids[-1])
            elif stage == "tool_result_reply":
                ctx = (
                    f"{ctx_prefix_txt}"
                    f"<|im_start|>user\n工具 {job['tool_name']}({job['task_id']}) 刚刚返回最新结果：{job['summary']}\n"
                    f"请用一句自然简短的口语直接播报核心结论，不要重复客套。<|im_end|>\n"
                    f"<|im_start|>assistant\n<think></think>"
                )
                cids = self.engine.tokenizer.encode(ctx, add_special_tokens=False)
                prefill_emb = self.engine.embed_fn(
                    torch.tensor([cids[:-1]], dtype=torch.long, device=self.engine.device)
                ).to(torch.bfloat16)
                last_tok = int(cids[-1])
            else:
                ctx = (
                    f"{ctx_prefix_txt}"
                    f"<|im_start|>user\n{job['user_text']}<|im_end|>\n"
                    f"<|im_start|>tool_delta\naction={job['action']} task={job['task_id']} "
                    f"tool={job['tool_name']} fields={','.join(job['fields'])}\n"
                )
                cids = self.engine.tokenizer.encode(ctx, add_special_tokens=False)
                job["prompt_header"] = ctx.split("\n")[-2]
                prefill_emb = self.engine.embed_fn(
                    torch.tensor([cids[:-1]], dtype=torch.long, device=self.engine.device)
                ).to(torch.bfloat16)
                last_tok = int(cids[-1])
            if prefill_emb.shape[1] > 0:
                self.engine.bt.prefill(1, prefill_emb, first=True)

        job["cur_tok"] = last_tok
        job["out_ids"] = []
        job["stage_started_at"] = time.perf_counter()

    def _finish_r1_stage(self, job: dict[str, Any], packets: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """Finalize completed Row-1 stage; returns updated job if transitioning Stage 1 -> Stage 2, else None."""
        raw_text = self.engine.tokenizer.decode(job["out_ids"], skip_special_tokens=True).strip()
        stage_ms = round((time.perf_counter() - job["stage_started_at"]) * 1000.0, 2)
        total_ms = round((time.perf_counter() - job["queued_at"]) * 1000.0, 2)
        stage = job["stage"]

        if stage == "plan_understand":
            clean = re.sub(r"<think>.*?</think>\s*", "", raw_text, flags=re.S).strip()
            if clean.startswith("<think>"):
                clean = re.sub(r"^<think>\s*", "", clean).strip()
            clean = clean or raw_text
            if not clean:
                if job.get("is_turn_end") and self.turn_spawned_count > 0:
                    self.awaiting_turn_summary = True
                return None
            self.turn_speech_summaries.append(clean)
            job["stage"] = "plan_tools_json"
            job["clause_text"] = clean
            job["max_tokens"] = 128
            self._begin_r1_prefill(job)
            return job

        if stage == "plan_tools_json":
            planned = _parse_json_array_after_open_bracket(raw_text)
            upsert_res = self.dynamic_upsert_planned_tasks_locked(planned, job.get("clause_text", ""))
            n_changed = len(upsert_res["spawned"]) + len(upsert_res["updated"])
            self.turn_spawned_count += n_changed
            packets.append({
                "type": "tasks_spawned",
                "t_frame": self.frame_idx,
                "t_ms": self.frame_idx * 80,
                "span_ms": job.get("span_ms"),
                "clause_text": job.get("clause_text", ""),
                "raw_plan_json": "[" + raw_text,
                "planned_count": len(planned),
                "spawned": upsert_res["spawned"],
                "updated": upsert_res["updated"],
                "elapsed_ms": total_ms,
                "is_turn_end": bool(job.get("is_turn_end")),
                "tasks_snapshot": self._tasks_snapshot(),
                "slot_order": ["NEW", "AMBIG"] + [self.slot_to_tid[k] for k in sorted(self.slot_to_tid.keys())],
            })
            if job.get("is_turn_end"):
                if self.turn_spawned_count > 0 or self.pending_tool_execs:
                    self.awaiting_turn_summary = True
                elif self.auto_reply and job.get("full_utt_feats") is not None:
                    self._enqueue_r1_job({
                        "kind": "speech_reply",
                        "stage": "speech_reply",
                        "feats": job["full_utt_feats"],
                        "max_tokens": 72,
                    })
            return None

        if stage == "reply_for_arg":
            clean = re.sub(r"<think>.*?</think>\s*", "", raw_text, flags=re.S).strip()
            if clean.startswith("<think>"):
                clean = re.sub(r"^<think>\s*", "", clean).strip()
            clean = clean or raw_text
            if not clean:
                return None
            job["stage"] = "arg_delta"
            job["user_text"] = clean
            job["max_tokens"] = 28
            self._begin_r1_prefill(job)
            return job

        if stage == "arg_delta":
            parsed = None
            try:
                parsed = json.loads(raw_text)
            except Exception:
                pass
            if isinstance(parsed, dict) and parsed:
                tid = job["task_id"]
                tr = self.arb.tasks.get(tid)
                changed: dict[str, Any] = {}
                if tr is not None:
                    for k, v in parsed.items():
                        if tr.args.get(k) != v:
                            changed[k] = v
                    if changed:
                        tr.args.update(changed)
                        for td in self.tasks:
                            if td["task_id"] == tid and isinstance(td.get("args"), dict):
                                td["args"].update(changed)
                        if tr.tier != RiskTier.T2_IRREVERSIBLE:
                            tr.dispatched_epoch = tr.epoch
                            tr.stage = TaskStage.INFLIGHT
                else:
                    changed = dict(parsed)
                packets.append({
                    "type": "arg_delta_event",
                    "arg_delta": {
                        "raw_json": raw_text,
                        "parsed": parsed,
                        "valid_json": True,
                        "tokens_generated": len(job["out_ids"]),
                        "elapsed_ms": total_ms,
                        "stage_ms": stage_ms,
                        "prompt_header": job.get("prompt_header", ""),
                        "source": "b2_async_clause",
                        "action": job["action"],
                        "task_id": tid,
                        "tool_name": job["tool_name"],
                    },
                    "changed_fields": changed,
                    "duplicate": len(changed) == 0,
                    "epoch": tr.epoch if tr is not None else 1,
                    "dispatched": bool(changed and tr is not None and tr.tier != RiskTier.T2_IRREVERSIBLE),
                    "clause_span_ms": job.get("clause_span_ms"),
                    "inferred_reply": job.get("user_text", ""),
                    "tasks_snapshot": self._tasks_snapshot(),
                })
                if changed:
                    delta_s = " ".join(f"{k}={v}" for k, v in changed.items())
                    self.kv_inject_queue.append({
                        "kind": "TASK_EVT",
                        "task_id": tid,
                        "tool_name": job["tool_name"],
                        "stage": tr.stage.value if tr is not None else "INFLIGHT",
                        "epoch": tr.epoch if tr is not None else 1,
                        "body": f"{delta_s} status={'EXECUTED' if (tr and tr.tier != RiskTier.T2_IRREVERSIBLE) else 'DRAFT_UPDATED'}",
                    })
                if (
                    self.auto_exec_tools
                    and tr is not None
                    and tr.tier != RiskTier.T2_IRREVERSIBLE
                    and job["action"] in ("SUPERSEDE", "PREPARE")
                    and (changed or is_query_tool(tr.tool_name))
                ):
                    self.pending_tool_execs.append({
                        "kind": "run",
                        "task_id": tid,
                        "tool_name": tr.tool_name,
                        "args": dict(tr.args),
                        "epoch": tr.epoch,
                        "action": job["action"],
                        "reason": f"{job['action']}_ARG_DELTA",
                    })
            else:
                packets.append({
                    "type": "arg_delta_empty",
                    "t_frame": self.frame_idx,
                    "task_id": job.get("task_id"),
                    "tool_name": job.get("tool_name"),
                    "action": job.get("action"),
                    "raw_json": raw_text,
                    "inferred_reply": job.get("user_text", ""),
                    "elapsed_ms": total_ms,
                })
            return None

        if stage in ("speech_reply", "tool_result_reply", "turn_summary_reply"):
            clean = re.sub(r"<think>.*?</think>\s*", "", raw_text, flags=re.S).strip()
            if clean.startswith("<think>"):
                clean = re.sub(r"^<think>\s*", "", clean).strip()
            clean = clean or raw_text
            if clean:
                self.turn_count += 1
                rep = {
                    "reply_id": job["job_id"],
                    "text": clean,
                    "raw_text": raw_text,
                    "tokens_generated": len(job["out_ids"]),
                    "elapsed_ms": total_ms,
                    "reply_wav_b64": None,
                    "source": stage,
                    "task_id": job.get("task_id"),
                }
                self.assistant_text = clean
                self.rep_toks = self.engine.tokenizer.encode(f"<|im_start|>assistant\n{clean}", add_special_tokens=False)
                self.rep_cursor = 0
                packets.append({"type": "assistant_reply", "reply": rep})
                self.pending_tts_replies.append(rep)
            return None

        return None

    @torch.inference_mode()
    def _step_r1_token(self, h1: torch.Tensor, packets: list[dict[str, Any]]) -> None:
        job = self.r1_active
        if job is None:
            return
        lm_dtype = self.engine.causal.lm_head.weight.dtype
        lg = self.engine.causal.lm_head(h1.view(1, 1, self.engine.hidden).to(lm_dtype))
        nxt = int(lg[0, 0].argmax().item())
        if nxt == self.eos_id or nxt == self.end_id or nxt == self.engine.pad_id or len(job["out_ids"]) >= job["max_tokens"]:
            self.r1_active = self._finish_r1_stage(job, packets)
        else:
            job["out_ids"].append(nxt)
            job["cur_tok"] = nxt
            # Fast early-stop for prefilled JSON array planner as soon as outer ']' closes!
            if job.get("stage") == "plan_tools_json":
                tok_s = self.engine.tokenizer.decode([nxt], skip_special_tokens=True)
                if "]" in tok_s:
                    cur_txt = "[" + self.engine.tokenizer.decode(job["out_ids"], skip_special_tokens=True).strip()
                    depth = 0
                    in_s = False
                    esc = False
                    closed = False
                    for ch in cur_txt:
                        if in_s:
                            if esc:
                                esc = False
                            elif ch == "\\":
                                esc = True
                            elif ch == '"':
                                in_s = False
                        else:
                            if ch == '"':
                                in_s = True
                            elif ch == "[":
                                depth += 1
                            elif ch == "]":
                                depth -= 1
                                if depth == 0:
                                    closed = True
                                    break
                    if closed:
                        self.r1_active = self._finish_r1_stage(job, packets)

    @torch.inference_mode()
    def push_pcm(self, pcm_16k: np.ndarray) -> list[dict[str, Any]]:
        """Process incoming 16kHz float32 audio chunk with TRUE non-blocking b=2 Row-0 + Row-1 execution."""
        self.last_pcm_ts = time.perf_counter()
        packets: list[dict[str, Any]] = []
        rms = float(np.sqrt(np.mean(pcm_16k**2))) if pcm_16k.size else 0.0
        with self.engine.lock:
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            new_frames = self.live_enc.push(pcm_16k)
            torch.cuda.synchronize()
            enc_ms_total = (time.perf_counter() - te0) * 1000.0
            enc_ms = enc_ms_total / max(1, len(new_frames)) if new_frames else 0.0

            damp = (2.0 * torch.sigmoid(self.engine.tx_head.ptr_a_damp.detach().float())).squeeze(-1).tolist()
            open_u = float(self.engine.raw_fusion.open_user_scale.detach().item())

            for feat in new_frames:
                if self.frame_idx + self.prefix_tokens + self.kv_injected_tokens >= 990:
                    packets.append({"type": "info", "msg": "Reached 990-slot KV buffer; click 重置会话 to clear."})
                    break
                # Flush 1 pending [TASK_EVT] / [TOOL_RES] streaming KV injection into Row-0 seamlessly!
                if self.kv_inject_queue:
                    kv_pkt = self._apply_kv_event_locked(self.kv_inject_queue.pop(0))
                    if kv_pkt is not None:
                        packets.append(kv_pkt)
                self.feats_history.append(feat)
                # Lightweight VAD for automatic real-9B turn-end reply AND incremental open-world clause planning
                if rms >= 0.015:
                    if self.speech_frames == 0 and self.preroll_feats:
                        self.utt_feats = list(self.preroll_feats[-8:])
                    self.speech_frames += 1
                    self.silent_frames = 0
                    self.clause_speech_frames += 1
                    self.clause_silent_frames = 0
                    self.utt_feats.append(feat)
                    if not self.armed:
                        self.new_speech_since_dispatch += 1
                        self.post_speech_pause = 0
                else:
                    self.preroll_feats.append(feat)
                    if len(self.preroll_feats) > 10:
                        self.preroll_feats.pop(0)
                    if not self.armed and self.new_speech_since_dispatch >= 4:
                        self.post_speech_pause += 1
                    if self.clause_speech_frames > 0:
                        self.clause_silent_frames += 1
                    if self.speech_frames > 0:
                        self.silent_frames += 1
                        self.utt_feats.append(feat)

                # Checkpoint 1: Mid-speech incremental clause planning (spawns & fires T0 queries WHILE user keeps talking!)
                if (
                    self.auto_spawn_tools
                    and not self.speaking
                    and len(self.r1_queue) < 2
                    and (
                        (self.clause_speech_frames >= 26 and self.clause_silent_frames >= 3)
                        or self.clause_speech_frames >= 54
                    )
                ):
                    c_start = max(0, self.plan_cursor - 1)
                    c_end = len(self.feats_history)
                    self.plan_cursor = c_end
                    self.clause_speech_frames = 0
                    self.clause_silent_frames = 0
                    c_slice = self.feats_history[c_start:c_end]
                    if len(c_slice) >= 10:
                        self._enqueue_r1_job(
                            {
                                "kind": "plan_clause",
                                "stage": "plan_understand",
                                "feats": torch.stack(c_slice[-120:], dim=0),
                                "span_ms": [c_start * 80, c_end * 80],
                                "is_turn_end": False,
                                "max_tokens": 48,
                            },
                            high_priority=True,
                        )

                # Checkpoint 2: Turn-end silence -> finalize tail clause planning & synthesize cohesive spoken answer
                if (
                    self.auto_reply
                    and not self.speaking
                    and self.speech_frames >= 5
                    and self.silent_frames >= 10
                    and not any(j["kind"] in ("speech_reply", "turn_summary_reply") for j in self.r1_queue)
                    and (self.r1_active is None or self.r1_active["kind"] not in ("speech_reply", "turn_summary_reply"))
                ):
                    rfeats = torch.stack(self.utt_feats[-360:], dim=0)
                    self.utt_feats = []
                    self.speech_frames = 0
                    self.silent_frames = 0
                    if self.auto_spawn_tools and self.clause_speech_frames >= 10:
                        c_start = max(0, self.plan_cursor - 1)
                        c_end = len(self.feats_history)
                        self.plan_cursor = c_end
                        self.clause_speech_frames = 0
                        self.clause_silent_frames = 0
                        c_slice = self.feats_history[c_start:c_end]
                        self._enqueue_r1_job(
                            {
                                "kind": "plan_clause",
                                "stage": "plan_understand",
                                "feats": torch.stack(c_slice[-120:], dim=0),
                                "full_utt_feats": rfeats,
                                "span_ms": [c_start * 80, c_end * 80],
                                "is_turn_end": True,
                                "max_tokens": 48,
                            },
                            high_priority=True,
                        )
                    else:
                        self.plan_cursor = len(self.feats_history)
                        self.clause_speech_frames = 0
                        self.clause_silent_frames = 0
                        # If a plan_clause is already running/queued, tag the latest one as turn_end!
                        pending_plans = [j for j in self.r1_queue if j["kind"] == "plan_clause"]
                        if pending_plans:
                            pending_plans[-1]["is_turn_end"] = True
                            pending_plans[-1]["full_utt_feats"] = rfeats
                        elif self.r1_active is not None and self.r1_active["kind"] == "plan_clause":
                            self.r1_active["is_turn_end"] = True
                            self.r1_active["full_utt_feats"] = rfeats
                        elif self.turn_spawned_count > 0:
                            self.awaiting_turn_summary = True
                        else:
                            self._enqueue_r1_job({"kind": "speech_reply", "stage": "speech_reply", "feats": rfeats, "max_tokens": 72})

                # Promote queued Row-1 background job if Row 1 is idle (non-blocking prefill on Row 1 only!)
                if self.r1_active is None and self.r1_queue:
                    nxt_job = self.r1_queue.pop(0)
                    self._begin_r1_prefill(nxt_job)
                    self.r1_active = nxt_job

                t = self.frame_idx
                is_closed = not self.speaking
                tok0 = self.engine.pad_id if is_closed else self.rep_toks[self.rep_cursor % len(self.rep_toks)]
                tok_txt = "" if is_closed else self.engine.tokenizer.decode([tok0], skip_special_tokens=True)
                if not is_closed:
                    self.rep_cursor += 1

                pb = torch.tensor(
                    [[[1.0 if self.speaking else 0.0, min(1.0, max(0, t - self.speak_start_frame) / 80.0)]]],
                    device=self.engine.device,
                    dtype=torch.float32,
                )
                delta0 = self.engine.state_adapter(self.s_for_adapter, pb).to(torch.bfloat16)
                self.engine.fusion_wrapper.delta_buf[0].copy_(delta0[0])
                self.engine.fusion_wrapper.delta_buf[1].zero_()

                # TRUE BatchedThinker b=2 lockstep: Row 0 listens while Row 1 decodes concurrently!
                b2_running = self.r1_active is not None
                torch.cuda.synchronize()
                tr0 = time.perf_counter()
                if b2_running:
                    _, _, _, _, hids = self.engine.bt.step(
                        [
                            {"row": 0, "token": tok0, "yield_in": False, "user": feat, "closed": is_closed, "bias": 0.0},
                            {"row": 1, "token": self.r1_active["cur_tok"], "yield_in": False, "user": None, "closed": False, "bias": 0.0},
                        ],
                        n_rows=2,
                    )
                    self._step_r1_token(hids[1], packets)
                else:
                    _, _, _, _, hids = self.engine.bt.step(
                        [{"row": 0, "token": tok0, "yield_in": False, "user": feat, "closed": is_closed, "bias": 0.0}],
                        n_rows=1,
                    )
                torch.cuda.synchronize()
                row0_ms = (time.perf_counter() - tr0) * 1000.0

                h0 = hids[0].view(1, 1, self.engine.hidden).to(torch.bfloat16)
                u0 = feat.view(1, 1, 1024)
                sp_mask = torch.tensor([[self.speaking]], device=self.engine.device, dtype=torch.bool)

                torch.cuda.synchronize()
                th0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tx = self.engine.tx_head.step_cached(
                        h0, u0, self.s_vec, self.k_vec, self.tmask, self.tx_kv, speaking_mask=sp_mask
                    )
                    base_y = float(self.engine.duplex.control_head(h0.to(self.engine.duplex.control_head.weight.dtype))[..., 0].float().item())
                    delta_y = float(tx["yield_delta"][0, -1].float().item())
                    y_prob = float(1.0 / (1.0 + math.exp(-(base_y + delta_y))))
                torch.cuda.synchronize()
                head_ms = (time.perf_counter() - th0) * 1000.0

                # Adaptive Row-1 bonus token(s): on silent frames when user is waiting for reply, run 2 bonus tokens (3x faster!)
                bonus_n = 2 if (rms < 0.015 and not self.speaking) else (1 if (enc_ms + row0_ms + head_ms) < 62.0 else 0)
                for _ in range(bonus_n):
                    if self.r1_active is None:
                        break
                    tb0 = time.perf_counter()
                    _, _, _, _, hids_b = self.engine.bt.step(
                        [{"row": 1, "token": self.r1_active["cur_tok"], "yield_in": False, "user": None, "closed": False, "bias": 0.0}],
                        n_rows=2,
                    )
                    self._step_r1_token(hids_b[1], packets)
                    torch.cuda.synchronize()
                    row0_ms += (time.perf_counter() - tb0) * 1000.0

                act_p = F.softmax(tx["act_logits"][0, -1].float(), dim=-1)
                ptr_p = F.softmax(tx["ptr_logits"][0, -1].float(), dim=-1)
                conf_p = F.softmax(tx["confirm_logits"][0, -1].float(), dim=-1)
                g_h = float(tx["channel_gates"][0, -1, 0].float().item())
                g_a = float(tx["channel_gates"][0, -1, 1].float().item())

                # Orthogonal Yield check (stops assistant voice without canceling tasks!)
                y_fired_now = False
                if self.speaking and not self.yielded and y_prob >= self.yld_th:
                    self.yielded = True
                    self.speaking = False
                    y_fired_now = True

                # Threshold vector & Dual-Row Clean-Ear verification logic
                th_vec = torch.tensor(
                    [float(self.th_by_act.get(ID_TO_ACTION[aid], self.act_th)) for aid in range(1, 6)],
                    device=act_p.device,
                )
                scout_vec = (th_vec * 0.65).clamp(min=0.38, max=0.72)
                non_wait = act_p[1:]
                hard_pass = non_wait >= th_vec

                # Clause-by-clause re-arm (NO dead 1s cooldown!):
                #   1. Probability hysteresis dip (< 0.55) -> re-arms immediately on rising edge
                #   2. Multi-clause continuous speech (>= 4 new speech frames + 160ms pause OR >= 10 speech frames) -> re-arms for next clause!
                if not self.armed:
                    if float(non_wait.max().item()) < 0.55 and t >= self.last_dispatch_frame + 2:
                        self.armed = True
                        self.arm_reason = "RISING_EDGE"
                    elif self.new_speech_since_dispatch >= 4 and (self.post_speech_pause >= 2 or self.new_speech_since_dispatch >= 10):
                        self.armed = True
                        self.arm_reason = "CLAUSE_CONTINUATION"

                row1_event = None
                arbiter_event = None
                chosen_act, chosen_ptr = None, None
                tx_head_enabled = bool(self.tasks) and (not self.free_mode or self.speaking or self.turn_count >= 1)

                if tx_head_enabled and t >= 2 and self.armed and t >= self.veto_until:
                    if bool(hard_pass.any().item()):
                        cand = torch.where(hard_pass, non_wait, torch.full_like(non_wait, -1.0))
                        r0_act = ID_TO_ACTION[int(cand.argmax().item()) + 1]
                        r0_p = float(cand.max().item())
                        r0_pi = int(ptr_p.argmax().item())
                        r0_ptr = "NEW" if r0_pi == PTR_NEW else ("AMBIG" if r0_pi == PTR_AMBIG else self.slot_to_tid.get(r0_pi, f"SLOT_{r0_pi}"))

                        if self.speaking and self.verify_mode == "dual_row":
                            r1_ap, r1_pp, v_ms = self._run_row1_clean_ear_at_now()
                            self.row1_calls += 1
                            r1_nw = r1_ap[1:]
                            r1_hard = r1_nw >= th_vec
                            r1_pi = int(r1_pp.argmax().item())
                            r1_ptr = "NEW" if r1_pi == PTR_NEW else ("AMBIG" if r1_pi == PTR_AMBIG else self.slot_to_tid.get(r1_pi, f"SLOT_{r1_pi}"))
                            if bool(r1_hard.any().item()):
                                c1 = torch.where(r1_hard, r1_nw, torch.full_like(r1_nw, -1.0))
                                r1_act = ID_TO_ACTION[int(c1.argmax().item()) + 1]
                                verdict = "PTR_UPGRADED" if (r1_ptr != r0_ptr) else "CONFIRMED"
                                chosen_act, chosen_ptr = r1_act, r1_ptr
                            elif float(r1_nw.max().item()) >= 0.45:
                                verdict = "PTR_UPGRADED" if (r1_ptr != r0_ptr) else "CONFIRMED"
                                chosen_act, chosen_ptr = r0_act, r1_ptr
                            else:
                                verdict = "VETOED"
                                self.veto_until = t + 5
                                self.scout_deadline = None
                            row1_event = {
                                "trigger_type": "HARD_TRIGGER",
                                "t_frame": t,
                                "verify_ms": round(v_ms, 2),
                                "r0_pred": {"action": r0_act, "target": r0_ptr, "prob": round(r0_p, 4)},
                                "r1_clean_ear": {
                                    "act_probs": {ACTIONS[i]: round(float(r1_ap[i].item()), 4) for i in range(len(ACTIONS))},
                                    "ptr_probs": _format_ptr_dict(r1_pp, self.slot_to_tid),
                                    "top_ptr": r1_ptr,
                                },
                                "verdict": verdict,
                            }
                        else:
                            chosen_act, chosen_ptr = r0_act, r0_ptr
                    elif self.speaking and self.verify_mode == "dual_row":
                        if self.scout_deadline is None and bool((non_wait >= scout_vec).any().item()):
                            self.scout_deadline = t + 4
                        if self.scout_deadline is not None and t >= self.scout_deadline:
                            self.scout_deadline = None
                            r1_ap, r1_pp, v_ms = self._run_row1_clean_ear_at_now()
                            self.row1_calls += 1
                            r1_nw = r1_ap[1:]
                            r1_hard = r1_nw >= th_vec
                            r1_pi = int(r1_pp.argmax().item())
                            r1_ptr = "NEW" if r1_pi == PTR_NEW else ("AMBIG" if r1_pi == PTR_AMBIG else self.slot_to_tid.get(r1_pi, f"SLOT_{r1_pi}"))
                            if bool(r1_hard.any().item()):
                                c1 = torch.where(r1_hard, r1_nw, torch.full_like(r1_nw, -1.0))
                                r1_act = ID_TO_ACTION[int(c1.argmax().item()) + 1]
                                verdict = "SCOUT_RESCUED"
                                chosen_act, chosen_ptr = r1_act, r1_ptr
                            else:
                                verdict = "SCOUT_DISMISSED"
                                self.veto_until = t + 6
                            row1_event = {
                                "trigger_type": "SOFT_SCOUT",
                                "t_frame": t,
                                "verify_ms": round(v_ms, 2),
                                "r1_clean_ear": {
                                    "act_probs": {ACTIONS[i]: round(float(r1_ap[i].item()), 4) for i in range(len(ACTIONS))},
                                    "ptr_probs": _format_ptr_dict(r1_pp, self.slot_to_tid),
                                    "top_ptr": r1_ptr,
                                },
                                "verdict": verdict,
                            }

                if chosen_act is not None:
                    clause_start = max(0, self.last_dispatch_frame - 2) if self.last_dispatch_frame > 0 else 0
                    clause_end = t + 1
                    trig_reason = self.arm_reason
                    self.last_dispatch_frame = clause_end
                    self.armed = False
                    self.new_speech_since_dispatch = 0
                    self.post_speech_pause = 0

                    tn = self.arb.tasks[chosen_ptr].tool_name if chosen_ptr in self.arb.tasks else (self.tasks[0]["tool_name"] if self.tasks else "unknown")
                    rec = self.arb.propose(chosen_act, task_id=chosen_ptr, tool_name=tn, now_ms=t * 80)
                    r1_queued = False
                    if rec.accepted and chosen_act in ("HOLD", "SUPERSEDE", "PREPARE") and chosen_ptr in self.arb.tasks:
                        tr_obj = self.arb.tasks[chosen_ptr]
                        if isinstance(tr_obj.args, dict) and tr_obj.args:
                            clause_slice = self.feats_history[clause_start:clause_end]
                            if clause_slice:
                                self._enqueue_r1_job(
                                    {
                                        "kind": "arg_clause",
                                        "stage": "reply_for_arg",
                                        "action": chosen_act,
                                        "task_id": chosen_ptr,
                                        "tool_name": tr_obj.tool_name,
                                        "fields": list(tr_obj.args.keys()),
                                        "feats": torch.stack(clause_slice[-160:], dim=0),
                                        "clause_span_ms": [clause_start * 80, clause_end * 80],
                                        "max_tokens": 36,
                                    },
                                    high_priority=True,
                                )
                                r1_queued = True
                    arbiter_event = {
                        "t_frame": t,
                        "t_ms": t * 80,
                        "action": chosen_act,
                        "target": chosen_ptr,
                        "epoch": rec.epoch,
                        "accepted": rec.accepted,
                        "dispatched": rec.dispatched,
                        "reason": rec.reason,
                        "trigger_reason": trig_reason,
                        "clause_span_ms": [clause_start * 80, clause_end * 80],
                        "row1_queued": r1_queued,
                        "tasks_snapshot": self._tasks_snapshot(),
                    }
                    # Queue immediate [TASK_EVT] feedback into Row-0 KV for terminal/state-changing events
                    if (not r1_queued) or (not rec.accepted):
                        self.kv_inject_queue.append({
                            "kind": "TASK_EVT",
                            "task_id": chosen_ptr or "",
                            "tool_name": tn,
                            "stage": self.arb.tasks[chosen_ptr].stage.value if chosen_ptr in self.arb.tasks else "NONE",
                            "epoch": rec.epoch,
                            "body": f"action={chosen_act} accepted={rec.accepted} reason={rec.reason}",
                        })
                    # Trigger or cancel background async tool execution according to TransactionArbiter verdict!
                    if self.auto_exec_tools and rec.accepted and chosen_ptr in self.arb.tasks:
                        tr_now = self.arb.tasks[chosen_ptr]
                        if chosen_act in ("HOLD", "CANCEL"):
                            self.pending_tool_execs.append({
                                "kind": "cancel",
                                "task_id": chosen_ptr,
                                "epoch": rec.epoch,
                                "reason": chosen_act,
                            })
                        elif chosen_act == "COMMIT" or (chosen_act in ("PREPARE", "SUPERSEDE") and not r1_queued):
                            self.pending_tool_execs.append({
                                "kind": "run",
                                "task_id": chosen_ptr,
                                "tool_name": tr_now.tool_name,
                                "args": dict(tr_now.args),
                                "epoch": rec.epoch,
                                "action": chosen_act,
                                "reason": f"{chosen_act}_AUTHORIZED",
                            })

                total_ms = enc_ms + row0_ms + head_ms
                packets.append({
                    "type": "frame",
                    "t": t,
                    "t_ms": t * 80,
                    "rms": round(rms, 4),
                    "speaking": self.speaking,
                    "mode": "TALKOVER" if not is_closed else "LISTEN",
                    "assistant_tok": tok_txt,
                    "lat_ms": {
                        "enc": round(enc_ms, 2),
                        "row0": round(row0_ms, 2),
                        "head": round(head_ms, 2),
                        "total": round(total_ms, 2),
                        "budget": 80.0,
                    },
                    "act_probs": {ACTIONS[i]: round(float(act_p[i].item()), 4) for i in range(len(ACTIONS))},
                    "ptr_probs": _format_ptr_dict(ptr_p, self.slot_to_tid),
                    "confirm_probs": {CONFIRM_CLASSES[i]: round(float(conf_p[i].item()), 4) for i in range(len(CONFIRM_CLASSES))},
                    "yield_info": {
                        "base_logit": round(base_y, 3),
                        "delta_logit": round(delta_y, 3),
                        "prob": round(y_prob, 4),
                        "threshold": self.yld_th,
                        "fired_now": y_fired_now,
                        "yielded": self.yielded,
                    },
                    "internals": {
                        "g_h": round(g_h, 3),
                        "g_a": round(g_a, 3),
                        "open_user_scale": round(open_u, 5),
                        "ptr_a_scale": round(float(damp[0 if is_closed else 1]), 4),
                        "prefix_tokens": self.prefix_tokens,
                        "ch2_kv_kib": 48.0,
                        "row1_calls": self.row1_calls,
                        "b2_active": self.r1_active is not None,
                        "r1_stage": self.r1_active["stage"] if self.r1_active else "idle",
                        "r1_tokens": len(self.r1_active["out_ids"]) if self.r1_active else 0,
                        "r1_queue_len": len(self.r1_queue),
                        "armed": self.armed,
                        "kv_pos": self.prefix_tokens + self.frame_idx + self.kv_injected_tokens,
                        "kv_max_len": 1024,
                        "kv_injected_events": self.kv_event_seq,
                        "kv_injected_tokens": self.kv_injected_tokens,
                        "backlog_frames": int(total_ms // 80.0),
                    },
                    "row1_event": row1_event,
                    "arbiter_event": arbiter_event,
                })
                self.frame_idx += 1

        return packets


# ---------------------------------------------------------------------------
# FastAPI App (REST + WebSocket + Edge-TTS helper)
# ---------------------------------------------------------------------------
ENGINE: Optional[PA9BLiveEngine] = None
app = FastAPI(title="PA-9B v4.2 A100 Glass-Box Live Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _synth_edge_wav_bytes(text: str, voice: str = "zh-CN-XiaoxiaoNeural", rate: str = "+0%") -> tuple[bytes, np.ndarray]:
    import edge_tts

    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "a.mp3"
        wav_p = Path(td) / "a.wav"
        await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "16000", "-ac", "1", str(wav_p)], check=True)
        wav_bytes = wav_p.read_bytes()
        arr, _ = sf.read(str(wav_p), dtype="float32")
        return wav_bytes, arr


def _pick_reply_voice(text: str, lang_hint: str = "zh") -> str:
    if re.search(r"[\u4e00-\u9fff]", text or ""):
        return "zh-CN-XiaoxiaoNeural"
    if lang_hint == "en":
        return "en-US-AriaNeural"
    return "zh-CN-XiaoxiaoNeural"


async def _attach_reply_audio(reply_obj: Optional[dict[str, Any]], lang_hint: str = "zh") -> None:
    if not reply_obj or not reply_obj.get("text"):
        return
    try:
        wb, arr = await _synth_edge_wav_bytes(reply_obj["text"], _pick_reply_voice(reply_obj["text"], lang_hint))
        reply_obj["reply_wav_b64"] = base64.b64encode(wb).decode("ascii")
        reply_obj["reply_duration_s"] = round(len(arr) / 16000.0, 2)
    except Exception as exc:
        reply_obj["reply_wav_b64"] = None
        reply_obj["tts_error"] = str(exc)


class TTSRequest(BaseModel):
    text: str
    voice: str = "zh-CN-XiaoxiaoNeural"
    rate: str = "+0%"


class ArgDeltaRequest(BaseModel):
    user_text: str
    action: str = "SUPERSEDE"
    task_id: str
    tool_name: str
    fields: list[str]


class PresetReplayRequest(BaseModel):
    preset_id: str
    tasks: Optional[list[dict]] = None
    trusted_credential: Optional[dict] = None
    prefix_text: Optional[str] = None
    suffix_text: Optional[str] = None
    act_th: Optional[float] = None
    yld_th: Optional[float] = None


class ToolExecRequest(BaseModel):
    task_id: str = "T1"
    tool_name: str
    args: dict[str, Any] = {}
    epoch: int = 1
    action: str = "RUN"


@app.get("/api/health")
async def api_health():
    assert ENGINE is not None
    return ENGINE.health_info()


@app.get("/api/tools")
async def api_tools():
    return tool_registry_info()


@app.get("/api/runs")
async def api_runs(limit: int = 30):
    return {
        "logs_dir": str(DEFAULT_RUN_LOGS_DIR),
        "drive_logs_dir": str(DEFAULT_DRIVE_LOGS_DIR),
        "drive_mounted": Path("/content/drive/MyDrive").is_dir(),
        "runs": list_recorded_runs(limit=limit),
    }


@app.get("/api/runs/{run_id}")
async def api_run_detail(run_id: str, include_frames: bool = False, frame_stride: int = 1, max_frames: int = 2000):
    data = load_recorded_run(run_id, include_frames=include_frames, frame_stride=frame_stride, max_frames=max_frames)
    if data is None:
        raise HTTPException(404, f"Run not found: {run_id}")
    return data


@app.get("/api/runs/{run_id}/audio.wav")
async def api_run_audio(run_id: str):
    data = load_recorded_run(run_id, include_frames=False)
    if data is None:
        raise HTTPException(404, f"Run not found: {run_id}")
    wav_p = Path(data["run_dir"]) / "user_audio.wav"
    if not wav_p.is_file():
        raise HTTPException(404, f"No recorded audio WAV for run: {run_id}")
    return FileResponse(str(wav_p), media_type="audio/wav", filename=f"{data['run_id']}.wav")


@app.post("/api/tool_exec")
async def api_tool_exec(req: ToolExecRequest):
    rec = SessionFlightRecorder(kind="tool_exec")
    rec.record_event("tool_exec_start", req.model_dump())
    res = await execute_tool_async(
        task_id=req.task_id, tool_name=req.tool_name, args=req.args, epoch=req.epoch, action=req.action
    )
    rec.record_event("tool_exec_done", res)
    rec.finish("ok" if res.get("ok") else "error")
    print(f"[RUN {rec.run_id}] tool_exec {req.task_id}({req.tool_name}) [{res['mode']}] {res['elapsed_ms']}ms ok={res['ok']}", flush=True)
    return {"run_id": rec.run_id, **res}


@app.get("/api/presets")
async def api_presets():
    return {"presets": BUILTIN_PRESETS}


@app.post("/api/tts")
async def api_tts(req: TTSRequest):
    wav_bytes, arr = await _synth_edge_wav_bytes(req.text, req.voice, req.rate)
    return {
        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        "duration_s": round(len(arr) / 16000.0, 2),
        "sample_rate": 16000,
    }


@app.post("/api/arg_delta")
async def api_arg_delta(req: ArgDeltaRequest):
    assert ENGINE is not None
    rec = SessionFlightRecorder(kind="arg_delta")
    rec.record_event("config_init", req.model_dump())
    out = ENGINE.generate_arg_delta(
        user_text=req.user_text, action=req.action, task_id=req.task_id, tool_name=req.tool_name, fields=req.fields
    )
    rec.record_event("arg_delta", {"arg_delta": out, "changed_fields": out.get("parsed") or {}})
    rec.finish("ok")
    return {"run_id": rec.run_id, **out}


@app.post("/api/preset_replay")
async def api_preset_replay(req: PresetReplayRequest):
    assert ENGINE is not None
    p = next((x for x in BUILTIN_PRESETS if x["id"] == req.preset_id), None)
    if p is None:
        raise HTTPException(404, f"Unknown preset_id={req.preset_id}")
    rec = SessionFlightRecorder(kind="preset_replay", client_info={"preset_id": req.preset_id})
    pre_txt = req.prefix_text if req.prefix_text is not None else p["sample_user_prefix"]
    suf_txt = req.suffix_text if req.suffix_text is not None else p["sample_user_suffix"]
    tasks_in = req.tasks if req.tasks is not None else p["tasks"]
    cred_in = req.trusted_credential if req.trusted_credential is not None else p.get("trusted_credential")
    rec.record_event("config_init", {
        "preset_id": p["id"], "lang": p["lang"], "prefix_text": pre_txt, "suffix_text": suf_txt,
        "act_th": req.act_th, "yld_th": req.yld_th, "trusted_credential": cred_in, "tasks": tasks_in,
    })
    _, pw = await _synth_edge_wav_bytes(pre_txt, p["voice"])
    _, sw = await _synth_edge_wav_bytes(suf_txt, p["voice"])
    pause = np.zeros(int(16000 * 0.35), dtype=np.float32)
    full = np.concatenate([pw, pause, sw])
    rec.record_audio_chunk(full)
    sp_start_s = max(0.16, (len(pw) + len(pause)) / 16000.0 - 0.48)

    buf = io.BytesIO()
    sf.write(buf, full, 16000, format="WAV")
    wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    res = ENGINE.eval_wav_glassbox(
        full,
        tasks_in,
        lang=p["lang"],
        assistant_text=p["assistant_speech"],
        sp_start_s=sp_start_s,
        trusted_cred=cred_in,
        act_th_override=req.act_th,
        yld_th_override=req.yld_th,
        arg_delta_req=p.get("arg_delta_tool"),
        user_transcript=f"{pre_txt} {suf_txt}",
    )
    await _attach_reply_audio(res["summary"].get("model_reply"), p["lang"])

    # Execute real/mock tools for accepted actions (plus live INFLIGHT real tools on preset #8)
    tool_exec_jobs = []
    seen_tids: set[str] = set()
    dr_sum = res["summary"]["dual_row"]
    dr_arb = dr_sum.get("arbiter") or {}
    dr_dec = dr_arb.get("decision") or {}
    final_tasks = dr_arb.get("final_tasks") or []
    arg_delta = res["summary"].get("arg_delta") or {}
    delta_parsed = arg_delta.get("parsed") if (arg_delta.get("valid_json") and isinstance(arg_delta.get("parsed"), dict)) else {}

    for ft in final_tasks:
        ft["exec_mode"] = "LIVE_API" if is_real_tool(ft["tool_name"]) else "MOCK"
        if dr_dec.get("accepted") and dr_sum.get("target") == ft["task_id"] and dr_sum.get("action") in ("SUPERSEDE", "PREPARE", "COMMIT"):
            merged_args = dict(ft.get("args") or {})
            if delta_parsed:
                merged_args.update(delta_parsed)
                ft["args"] = merged_args
            tool_exec_jobs.append((ft, dr_sum.get("action")))
            seen_tids.add(ft["task_id"])
    if p.get("auto_run_inflight"):
        for ft in final_tasks:
            if ft["task_id"] not in seen_tids and ft.get("stage") == "INFLIGHT" and is_real_tool(ft["tool_name"]):
                tool_exec_jobs.append((ft, "INFLIGHT_LIVE"))
                seen_tids.add(ft["task_id"])

    tool_execs_out = []
    if tool_exec_jobs:
        exec_res = await asyncio.gather(
            *(
                execute_tool_async(
                    task_id=ft["task_id"],
                    tool_name=ft["tool_name"],
                    args=dict(ft.get("args") or {}),
                    epoch=int(ft.get("epoch", 1)),
                    action=act_tag,
                )
                for ft, act_tag in tool_exec_jobs
            )
        )
        for (ft, _), er in zip(tool_exec_jobs, exec_res):
            ft["result"] = er["summary"]
            ft["exec_meta"] = {
                "status": "DONE" if er.get("ok") else "ERROR",
                "mode": er.get("mode"),
                "provider": er.get("provider"),
                "elapsed_ms": er.get("elapsed_ms"),
                "details": er.get("details"),
            }
            tool_execs_out.append(er)
            rec.record_event("tool_exec_done", er, t_frame=dr_sum.get("trigger_frame"))

    for f_row in res.get("frames", []):
        rec.record_frame(f_row)
    if res["summary"]["yield"].get("fired"):
        rec.record_event("yield_fired", res["summary"]["yield"], t_frame=res["summary"]["yield"].get("first_frame"))
    for tr in dr_sum.get("row1_traces") or []:
        rec.record_event("row1_clean_ear", tr, t_frame=tr.get("t_frame"))
    if dr_sum.get("action") and dr_sum.get("action") != "WAIT":
        rec.record_event("arbiter_decision", {
            "t_frame": dr_sum.get("trigger_frame"), "t_ms": dr_sum.get("trigger_ms"),
            "action": dr_sum.get("action"), "target": dr_sum.get("target"),
            "accepted": dr_dec.get("accepted"), "dispatched": dr_dec.get("dispatched"),
            "reason": dr_dec.get("reason"), "tasks_snapshot": final_tasks,
        }, t_frame=dr_sum.get("trigger_frame"))
    if arg_delta:
        rec.record_event("arg_delta", {"arg_delta": arg_delta, "changed_fields": delta_parsed}, t_frame=dr_sum.get("trigger_frame"))
    if res["summary"].get("model_reply"):
        mr_full = res["summary"]["model_reply"]
        if mr_full.get("reply_wav_b64"):
            rec.record_assistant_audio("reply", base64.b64decode(mr_full["reply_wav_b64"]))
        mr = {k: v for k, v in mr_full.items() if k != "reply_wav_b64"}
        rec.record_event("assistant_reply", {"reply": mr}, t_frame=len(res.get("frames", [])))
    rec.finish("ok")
    print(f"[RUN {rec.run_id}] preset_replay={p['id']} dr={dr_sum.get('action')}/{dr_sum.get('target')} yield={res['summary']['yield'].get('fired')} tools={len(tool_execs_out)}", flush=True)

    res["run_id"] = rec.run_id
    res["summary"]["tool_execs"] = tool_execs_out
    res["wav_b64"] = wav_b64
    res["preset"] = {"id": p["id"], "title": p["title"], "prefix_text": pre_txt, "suffix_text": suf_txt, "expected": p["expected"]}
    return res


@app.post("/api/eval_wav")
async def api_eval_wav(
    file: UploadFile = File(...),
    tasks_json: str = Form(...),
    lang: str = Form("zh"),
    assistant_text: str = Form(""),
    sp_start_s: float = Form(0.0),
    trusted_cred_json: str = Form(""),
    act_th: Optional[float] = Form(None),
    yld_th: Optional[float] = Form(None),
):
    assert ENGINE is not None
    rec = SessionFlightRecorder(kind="eval_wav", client_info={"filename": file.filename})
    raw = await file.read()
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / (file.filename or "audio.webm")
        out_p = Path(td) / "norm16k.wav"
        in_p.write_bytes(raw)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_p), "-ar", "16000", "-ac", "1", str(out_p)], check=True)
        wav, _ = sf.read(str(out_p), dtype="float32")
        wav_b64 = base64.b64encode(out_p.read_bytes()).decode("ascii")

    rec.record_audio_chunk(wav)
    tasks = json.loads(tasks_json)
    trusted = json.loads(trusted_cred_json) if trusted_cred_json.strip() else None
    rec.record_event("config_init", {
        "lang": lang, "sp_start_s": sp_start_s, "act_th": act_th, "yld_th": yld_th,
        "trusted_credential": trusted, "tasks": tasks,
    })
    res = ENGINE.eval_wav_glassbox(
        wav,
        tasks,
        lang=lang,
        assistant_text=assistant_text,
        sp_start_s=sp_start_s,
        trusted_cred=trusted,
        act_th_override=act_th,
        yld_th_override=yld_th,
    )
    await _attach_reply_audio(res["summary"].get("model_reply"), lang)
    for f_row in res.get("frames", []):
        rec.record_frame(f_row)
    dr_sum = res["summary"]["dual_row"]
    if dr_sum.get("action") and dr_sum.get("action") != "WAIT":
        dr_dec = (dr_sum.get("arbiter") or {}).get("decision") or {}
        rec.record_event("arbiter_decision", {
            "t_frame": dr_sum.get("trigger_frame"), "t_ms": dr_sum.get("trigger_ms"),
            "action": dr_sum.get("action"), "target": dr_sum.get("target"),
            "accepted": dr_dec.get("accepted"), "reason": dr_dec.get("reason"),
            "tasks_snapshot": (dr_sum.get("arbiter") or {}).get("final_tasks") or [],
        }, t_frame=dr_sum.get("trigger_frame"))
    if res["summary"].get("model_reply"):
        mr_full = res["summary"]["model_reply"]
        if mr_full.get("reply_wav_b64"):
            rec.record_assistant_audio("reply", base64.b64decode(mr_full["reply_wav_b64"]))
        mr = {k: v for k, v in mr_full.items() if k != "reply_wav_b64"}
        rec.record_event("assistant_reply", {"reply": mr}, t_frame=len(res.get("frames", [])))
    rec.finish("ok")
    print(f"[RUN {rec.run_id}] eval_wav frames={len(res.get('frames', []))} dr={dr_sum.get('action')}/{dr_sum.get('target')}", flush=True)
    res["run_id"] = rec.run_id
    res["wav_b64"] = wav_b64
    return res


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    assert ENGINE is not None
    await ws.accept()
    client_host = ws.client.host if ws.client else "unknown"
    rec = SessionFlightRecorder(kind="ws_live", client_info={"host": client_host})
    print(f"[RUN {rec.run_id}] ws_live OPEN from {client_host}", flush=True)

    sess = LiveDuplexSession(ENGINE)
    send_lock = asyncio.Lock()
    bg_tasks: set[asyncio.Task] = set()
    active_tool_jobs: dict[str, tuple[int, asyncio.Task]] = {}
    end_reason = "ws_closed"
    config_count = 0

    async def safe_send(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    def _log_outgoing_packet(p: dict[str, Any]) -> None:
        pt = p.get("type")
        tf = p.get("t") if "t" in p else p.get("t_frame", sess.frame_idx)
        if pt == "frame":
            rec.record_frame(p)
            yi = p.get("yield_info") or {}
            if yi.get("fired_now"):
                rec.record_event("yield_fired", yi, t_frame=tf)
                print(f"[RUN {rec.run_id}] YIELD @f={tf} ({tf*80}ms) p={yi.get('prob')}", flush=True)
            if p.get("row1_event"):
                r1 = p["row1_event"]
                rec.record_event("row1_clean_ear", r1, t_frame=tf)
                print(f"[RUN {rec.run_id}] ROW1 @f={tf} {r1.get('verdict')} ({r1.get('verify_ms')}ms)", flush=True)
            if p.get("arbiter_event"):
                ae = p["arbiter_event"]
                rec.record_event("arbiter_decision", ae, t_frame=tf)
                print(f"[RUN {rec.run_id}] ARBITER @f={tf} {ae.get('action')}->{ae.get('target')} ep={ae.get('epoch')} accepted={ae.get('accepted')} ({ae.get('reason')})", flush=True)
        elif pt == "kv_injected":
            rec.record_event("kv_injected", p, t_frame=tf)
            print(f"[RUN {rec.run_id}] KV_INJ #{p.get('event_id')} {p.get('kind')} {p.get('task_id')} +{p.get('tokens')}tok kv={p.get('total_kv_pos')}", flush=True)
        elif pt == "arg_delta_event":
            rec.record_event("arg_delta", p, t_frame=tf)
            ad = p.get("arg_delta") or {}
            print(f"[RUN {rec.run_id}] ARG_DELTA {ad.get('task_id')}({ad.get('tool_name')}) changed={p.get('changed_fields')} ({ad.get('elapsed_ms')}ms)", flush=True)
        elif pt == "arg_delta_empty":
            rec.record_event("arg_delta_empty", p, t_frame=tf)
            print(f"[RUN {rec.run_id}] ARG_DELTA_EMPTY {p.get('task_id')} raw={str(p.get('raw_json',''))[:60]}", flush=True)
        elif pt == "tasks_spawned":
            rec.record_event("tasks_spawned", p, t_frame=tf)
            sp = [f"{x['task_id']}:{x['tool_name']}({x['tier']})" for x in p.get("spawned", [])]
            up = [f"{x['task_id']}:{x['tool_name']}({x['diff']})" for x in p.get("updated", [])]
            print(f"[RUN {rec.run_id}] SPAWN @f={tf} clause=\"{str(p.get('clause_text',''))[:60]}\" spawned={sp} updated={up}", flush=True)
        elif pt == "assistant_reply":
            rep_clean = {k: v for k, v in (p.get("reply") or {}).items() if k != "reply_wav_b64"}
            rec.record_event("assistant_reply", {"reply": rep_clean}, t_frame=tf)
            print(f"[RUN {rec.run_id}] REPLY ({rep_clean.get('source')}) {rep_clean.get('elapsed_ms')}ms: {str(rep_clean.get('text',''))[:80]}", flush=True)

    async def synth_and_push_tts(rep_obj: dict[str, Any], lang_hint: str) -> None:
        try:
            await _attach_reply_audio(rep_obj, lang_hint)
            saved_wav = None
            if rep_obj.get("reply_wav_b64"):
                saved_wav = rec.record_assistant_audio(rep_obj.get("reply_id"), base64.b64decode(rep_obj["reply_wav_b64"]))
            rec.record_event("assistant_reply_audio", {
                "reply_id": rep_obj.get("reply_id"),
                "has_wav": bool(rep_obj.get("reply_wav_b64")),
                "saved_file": saved_wav,
                "duration_s": rep_obj.get("reply_duration_s"),
                "tts_error": rep_obj.get("tts_error"),
            }, t_frame=sess.frame_idx)
            if rep_obj.get("reply_wav_b64"):
                await safe_send({
                    "type": "assistant_reply_audio",
                    "reply_id": rep_obj.get("reply_id"),
                    "reply_wav_b64": rep_obj["reply_wav_b64"],
                    "reply_duration_s": rep_obj.get("reply_duration_s"),
                })
        except Exception as exc:
            rec.record_event("error", {"stage": "tts", "error": str(exc)}, t_frame=sess.frame_idx)

    def spawn_tts_for_pending() -> None:
        while sess.pending_tts_replies:
            rep_obj = sess.pending_tts_replies.pop(0)
            t_bg = asyncio.create_task(synth_and_push_tts(rep_obj, sess.lang))
            bg_tasks.add(t_bg)
            t_bg.add_done_callback(bg_tasks.discard)

    async def cancel_tool_job(tid: str, reason: str) -> None:
        entry = active_tool_jobs.pop(tid, None)
        if entry is not None:
            old_ep, old_task = entry
            if not old_task.done():
                old_task.cancel()
            sess.task_exec_meta[tid] = {"status": "CANCELED", "reason": reason, "epoch": old_ep}
            pkt = {
                "type": "tool_exec_cancelled",
                "task_id": tid,
                "epoch": old_ep,
                "reason": reason,
                "t_frame": sess.frame_idx,
                "t_ms": sess.frame_idx * 80,
                "tasks_snapshot": sess._tasks_snapshot(),
            }
            rec.record_event("tool_exec_cancelled", pkt, t_frame=sess.frame_idx)
            print(f"[RUN {rec.run_id}] TOOL_CANCEL {tid} ep={old_ep} ({reason})", flush=True)
            await safe_send(pkt)

    async def cancel_all_tool_jobs(reason: str = "SESSION_RESET") -> None:
        for tid in list(active_tool_jobs.keys()):
            entry = active_tool_jobs.pop(tid, None)
            if entry is not None and not entry[1].done():
                entry[1].cancel()

    async def schedule_tool_job(
        *,
        task_id: str,
        tool_name: str,
        args: dict[str, Any],
        epoch: int,
        action: str = "RUN",
        reason: str = "AUTO",
        announce: Optional[bool] = None,
    ) -> None:
        if task_id in active_tool_jobs:
            await cancel_tool_job(task_id, f"SUPERSEDED_BY_EP_{epoch}")
        mode = "LIVE_API" if is_real_tool(tool_name) else "MOCK"
        start_f = sess.frame_idx
        sess.task_exec_meta[task_id] = {
            "status": "RUNNING",
            "mode": mode,
            "epoch": epoch,
            "started_frame": start_f,
            "reason": reason,
        }
        start_pkt = {
            "type": "tool_exec_start",
            "task_id": task_id,
            "tool_name": tool_name,
            "epoch": epoch,
            "mode": mode,
            "args": args,
            "action": action,
            "reason": reason,
            "t_frame": start_f,
            "t_ms": start_f * 80,
            "tasks_snapshot": sess._tasks_snapshot(),
        }
        rec.record_event("tool_exec_start", start_pkt, t_frame=start_f)
        print(f"[RUN {rec.run_id}] TOOL_START {task_id}({tool_name}) [{mode}] ep={epoch} args={args} ({reason})", flush=True)
        await safe_send(start_pkt)

        async def _worker() -> None:
            try:
                res = await execute_tool_async(
                    task_id=task_id, tool_name=tool_name, args=args, epoch=epoch, action=action
                )
            except asyncio.CancelledError:
                return
            finally:
                cur_entry = active_tool_jobs.get(task_id)
                if cur_entry is not None and cur_entry[0] == epoch:
                    active_tool_jobs.pop(task_id, None)

            # Strict Epoch & Stage Fencing: drop late results if user canceled/held or superseded!
            tr = sess.arb.tasks.get(task_id)
            if tr is not None and (tr.stage in (TaskStage.CANCELED, TaskStage.HELD) or tr.epoch > epoch):
                sess.task_exec_meta[task_id] = {
                    "status": "DROPPED",
                    "mode": res.get("mode", mode),
                    "epoch": epoch,
                    "reason": f"FENCED(stage={tr.stage.value},cur_ep={tr.epoch})",
                }
                drop_pkt = {
                    "type": "tool_exec_dropped",
                    "task_id": task_id,
                    "tool_name": tool_name,
                    "job_epoch": epoch,
                    "current_epoch": tr.epoch,
                    "current_stage": tr.stage.value,
                    "mode": res.get("mode", mode),
                    "elapsed_ms": res.get("elapsed_ms"),
                    "summary": res.get("summary"),
                    "start_frame": start_f,
                    "t_frame": sess.frame_idx,
                    "t_ms": sess.frame_idx * 80,
                    "tasks_snapshot": sess._tasks_snapshot(),
                }
                rec.record_event("tool_exec_dropped", drop_pkt, t_frame=sess.frame_idx)
                print(f"[RUN {rec.run_id}] TOOL_DROPPED {task_id} ep={epoch} vs cur_ep={tr.epoch} stage={tr.stage.value}", flush=True)
                await safe_send(drop_pkt)
                return

            # Immediately populate task result + meta so UI displays real API result at ~150ms (before 480ms KV inject!)
            sess.task_results[task_id] = res["summary"].strip()
            sess.task_exec_meta[task_id] = {
                "status": "DONE" if res.get("ok", True) else "ERROR",
                "mode": res.get("mode", mode),
                "provider": res.get("provider", ""),
                "elapsed_ms": res.get("elapsed_ms"),
                "epoch": epoch,
                "details": res.get("details"),
            }
            if task_id in sess.arb.tasks:
                sess.arb.tasks[task_id].stage = TaskStage.COMPLETED
            for td in sess.tasks:
                if td["task_id"] == task_id:
                    td["stage"] = "COMPLETED"
                    td["result"] = res["summary"].strip()
            done_pkt = {
                "type": "tool_exec_done",
                **res,
                "start_frame": start_f,
                "t_frame": sess.frame_idx,
                "t_ms": sess.frame_idx * 80,
                "tasks_snapshot": sess._tasks_snapshot(),
            }
            rec.record_event("tool_exec_done", done_pkt, t_frame=sess.frame_idx)
            print(f"[RUN {rec.run_id}] TOOL_DONE {task_id}({tool_name}) [{res.get('mode')}] {res.get('elapsed_ms')}ms ok={res.get('ok')} -> {str(res.get('summary',''))[:80]}", flush=True)
            await safe_send(done_pkt)

            kv_pkt = await asyncio.to_thread(
                sess.inject_external_result,
                task_id=task_id,
                tool_name=tool_name,
                result_text=res["summary"],
                stage="COMPLETED",
                preserve_epoch=True,
                exec_meta=res,
            )
            if kv_pkt is not None:
                _log_outgoing_packet(kv_pkt)
                await safe_send(kv_pkt)

            # Check if a cohesive turn summary is waiting for all active tools & planners to complete!
            has_pending_plan = (sess.r1_active is not None and sess.r1_active.get("kind") == "plan_clause") or any(
                j.get("kind") == "plan_clause" for j in sess.r1_queue
            )
            if sess.awaiting_turn_summary and len(active_tool_jobs) == 0 and not sess.pending_tool_execs and not has_pending_plan:
                if sess.enqueue_turn_summary_reply():
                    idle_pkts = await asyncio.to_thread(sess.flush_r1_if_idle)
                    for ip in idle_pkts:
                        _log_outgoing_packet(ip)
                        await safe_send(ip)
                    spawn_tts_for_pending()
                return

            do_ann = sess.auto_announce_results if announce is None else bool(announce)
            if do_ann and res.get("ok") and is_query_tool(tool_name) and not sess.awaiting_turn_summary:
                queued = sess.enqueue_tool_result_announce(task_id, tool_name, res["summary"], res.get("mode", mode))
                if queued:
                    idle_pkts = await asyncio.to_thread(sess.flush_r1_if_idle)
                    for ip in idle_pkts:
                        _log_outgoing_packet(ip)
                        await safe_send(ip)
                    spawn_tts_for_pending()

        t_job = asyncio.create_task(_worker())
        active_tool_jobs[task_id] = (epoch, t_job)
        bg_tasks.add(t_job)
        t_job.add_done_callback(bg_tasks.discard)

    async def drain_pending_tool_execs() -> None:
        while sess.pending_tool_execs:
            ev = sess.pending_tool_execs.pop(0)
            if ev["kind"] == "cancel":
                await cancel_tool_job(ev["task_id"], ev.get("reason", "CANCEL"))
            elif ev["kind"] == "run":
                await schedule_tool_job(
                    task_id=ev["task_id"],
                    tool_name=ev["tool_name"],
                    args=ev.get("args") or {},
                    epoch=int(ev.get("epoch", 1)),
                    action=ev.get("action", "RUN"),
                    reason=ev.get("reason", "VOICE_TRIGGER"),
                    announce=False if ev.get("suppress_announce") else None,
                )
        # If turn ended and all earlier mid-speech tools & planners ALREADY finished, fire cohesive summary now!
        has_pending_plan = (sess.r1_active is not None and sess.r1_active.get("kind") == "plan_clause") or any(
            j.get("kind") == "plan_clause" for j in sess.r1_queue
        )
        if sess.awaiting_turn_summary and len(active_tool_jobs) == 0 and not sess.pending_tool_execs and not has_pending_plan:
            if sess.enqueue_turn_summary_reply():
                idle_pkts = await asyncio.to_thread(sess.flush_r1_if_idle)
                for ip in idle_pkts:
                    _log_outgoing_packet(ip)
                    await safe_send(ip)
                spawn_tts_for_pending()

    try:
        await safe_send({"type": "run_started", "run_id": rec.run_id})
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                end_reason = f"client_disconnect(code={msg.get('code')})"
                break
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], dtype=np.float32)
                rec.record_audio_chunk(pcm)
                pkts = await asyncio.to_thread(sess.push_pcm, pcm)
                for p in pkts:
                    _log_outgoing_packet(p)
                    await safe_send(p)
                spawn_tts_for_pending()
                await drain_pending_tool_execs()
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                kind = data.get("type")
                if kind == "config":
                    await cancel_all_tool_jobs("SESSION_RESET")
                    prev_cfg = {
                        "lang": sess.lang, "verify_mode": sess.verify_mode, "speaking": sess.speaking,
                        "auto_reply": sess.auto_reply, "auto_exec_tools": sess.auto_exec_tools,
                        "auto_announce_results": sess.auto_announce_results,
                        "act_th": sess.act_th, "yld_th": sess.yld_th,
                        "trusted_credential": sess.trusted_cred,
                    }
                    resp = await asyncio.to_thread(
                        sess.reset_state,
                        data.get("tasks", BUILTIN_PRESETS[0]["tasks"]),
                        lang=data.get("lang", "zh"),
                        assistant_text=data.get("assistant_text", ""),
                        trusted_cred=data.get("trusted_credential"),
                        speaking=bool(data.get("speaking", False)),
                        verify_mode=data.get("verify_mode", "dual_row"),
                        auto_reply=bool(data.get("auto_reply", True)),
                        auto_exec_tools=bool(data.get("auto_exec_tools", True)),
                        auto_announce_results=bool(data.get("auto_announce_results", True)),
                        auto_spawn_tools=bool(data.get("auto_spawn_tools", True)),
                        free_mode=data.get("free_mode"),
                        act_th=data.get("act_th"),
                        yld_th=data.get("yld_th"),
                    )
                    resp["run_id"] = rec.run_id
                    ev_name = "config_init" if config_count == 0 else "config_update"
                    config_count += 1
                    rec.record_event(ev_name, {
                        "preset_id": data.get("preset_id"),
                        "lang": sess.lang, "verify_mode": sess.verify_mode, "speaking": sess.speaking,
                        "auto_reply": sess.auto_reply, "auto_exec_tools": sess.auto_exec_tools,
                        "auto_announce_results": sess.auto_announce_results,
                        "auto_run_inflight": bool(data.get("auto_run_inflight", False)),
                        "act_th": sess.act_th, "yld_th": sess.yld_th, "per_action_th": dict(sess.th_by_act),
                        "trusted_credential": sess.trusted_cred,
                        "prefix_tokens": resp.get("prefix_tokens"), "prefill_ms": resp.get("prefill_ms"),
                        "tasks": resp.get("tasks"),
                        "prev_config": prev_cfg if config_count > 1 else None,
                    }, t_frame=sess.frame_idx)
                    print(f"[RUN {rec.run_id}] {ev_name} preset={data.get('preset_id')} tasks={[t['task_id']+':'+t['tool_name'] for t in resp.get('tasks',[])]} th=({sess.act_th},{sess.yld_th})", flush=True)
                    await safe_send(resp)
                    if data.get("auto_run_inflight"):
                        for tr in list(sess.arb.tasks.values()):
                            if tr.stage == TaskStage.INFLIGHT and is_query_tool(tr.tool_name):
                                await schedule_tool_job(
                                    task_id=tr.task_id,
                                    tool_name=tr.tool_name,
                                    args=dict(tr.args),
                                    epoch=tr.epoch,
                                    action="INFLIGHT_AUTO",
                                    reason="AUTO_START_QUERY",
                                    announce=bool(data.get("auto_announce_results", False)),
                                )
                elif kind == "set_thresholds":
                    upd = sess.update_thresholds(
                        act_th=data.get("act_th"),
                        yld_th=data.get("yld_th"),
                        per_action_th=data.get("per_action_th"),
                    )
                    rec.record_event("param_change", {
                        "param": "thresholds", "before": upd["before"], "after": upd["after"], "source": "ws_set_thresholds"
                    }, t_frame=sess.frame_idx)
                    print(f"[RUN {rec.run_id}] PARAM thresholds {upd['before']['act_th']}/{upd['before']['yld_th']} -> {upd['after']['act_th']}/{upd['after']['yld_th']}", flush=True)
                    await safe_send(upd)
                elif kind == "run_tool":
                    tid = str(data.get("task_id", "")).strip()
                    before_args = dict(sess.arb.tasks[tid].args) if tid in sess.arb.tasks else None
                    info = sess.update_task_args(tid, data.get("args_override"))
                    if info is not None:
                        if before_args is not None and before_args != info["args"]:
                            rec.record_event("param_change", {
                                "param": f"task.{tid}.args", "before": before_args, "after": info["args"], "source": "ws_run_tool"
                            }, t_frame=sess.frame_idx)
                        await schedule_tool_job(
                            task_id=info["task_id"],
                            tool_name=info["tool_name"],
                            args=info["args"],
                            epoch=info["epoch"],
                            action="MANUAL_RUN",
                            reason="UI_RUN_TOOL",
                            announce=data.get("announce"),
                        )
                    else:
                        err = f"Unknown task_id={tid}"
                        rec.record_event("error", {"stage": "run_tool", "error": err}, t_frame=sess.frame_idx)
                        await safe_send({"type": "error", "error": err})
                elif kind == "run_all_queries":
                    ran = 0
                    for tr in list(sess.arb.tasks.values()):
                        if tr.stage != TaskStage.CANCELED and is_query_tool(tr.tool_name):
                            await schedule_tool_job(
                                task_id=tr.task_id,
                                tool_name=tr.tool_name,
                                args=dict(tr.args),
                                epoch=tr.epoch,
                                action="RUN_ALL_QUERIES",
                                reason="UI_RUN_ALL_QUERIES",
                                announce=data.get("announce"),
                            )
                            ran += 1
                    if ran == 0:
                        await safe_send({"type": "info", "msg": "当前任务表中没有可执行的查询类工具（T0）。"})
                elif kind == "set_auto_exec":
                    before = {"auto_exec_tools": sess.auto_exec_tools, "auto_announce_results": sess.auto_announce_results}
                    if "auto_exec_tools" in data:
                        sess.auto_exec_tools = bool(data["auto_exec_tools"])
                    if "auto_announce_results" in data:
                        sess.auto_announce_results = bool(data["auto_announce_results"])
                    after = {"auto_exec_tools": sess.auto_exec_tools, "auto_announce_results": sess.auto_announce_results}
                    rec.record_event("param_change", {"param": "auto_exec", "before": before, "after": after, "source": "ws_set_auto_exec"}, t_frame=sess.frame_idx)
                    await safe_send({"type": "auto_exec_state", **after})
                elif kind == "generate_reply":
                    ok = sess.request_manual_reply()
                    rec.record_event("manual_reply_requested", {"queued": ok, "r1_queue_len": len(sess.r1_queue)}, t_frame=sess.frame_idx)
                    await safe_send({"type": "reply_queued", "queued": ok, "r1_queue_len": len(sess.r1_queue)})
                elif kind == "inject_result":
                    kv_pkt = await asyncio.to_thread(
                        sess.inject_external_result,
                        task_id=str(data.get("task_id", "")),
                        tool_name=str(data.get("tool_name", "")),
                        result_text=str(data.get("result_text", "")),
                        stage=str(data.get("stage", "COMPLETED")),
                    )
                    if kv_pkt is not None:
                        _log_outgoing_packet(kv_pkt)
                        await safe_send(kv_pkt)
                elif kind == "set_auto_reply":
                    prev = sess.auto_reply
                    sess.auto_reply = bool(data.get("auto_reply", True))
                    rec.record_event("param_change", {"param": "auto_reply", "before": prev, "after": sess.auto_reply, "source": "ws_set_auto_reply"}, t_frame=sess.frame_idx)
                    await safe_send({"type": "auto_reply_state", "auto_reply": sess.auto_reply})
                elif kind == "set_speaking":
                    resp = sess.set_speaking(bool(data.get("speaking", False)))
                    rec.record_event("param_change", {
                        "param": "speaking", "before": resp.get("prev_speaking"), "after": resp["speaking"], "source": "ws_set_speaking"
                    }, t_frame=sess.frame_idx)
                    await safe_send(resp)
                elif kind == "set_verify_mode":
                    prev = sess.verify_mode
                    sess.verify_mode = str(data.get("verify_mode", "dual_row"))
                    rec.record_event("param_change", {"param": "verify_mode", "before": prev, "after": sess.verify_mode, "source": "ws_set_verify_mode"}, t_frame=sess.frame_idx)
                    await safe_send({"type": "verify_mode", "verify_mode": sess.verify_mode})
                elif kind == "client_event":
                    rec.record_event(
                        "client_error" if data.get("level") == "error" else "client_event",
                        {"name": data.get("name"), "detail": data.get("detail")},
                        t_frame=sess.frame_idx,
                    )
                elif kind == "ping":
                    await safe_send({"type": "pong", "ts": time.time()})
    except WebSocketDisconnect as exc:
        end_reason = f"ws_disconnect(code={getattr(exc, 'code', None)})"
    except Exception as exc:
        end_reason = f"exception:{type(exc).__name__}:{exc}"
        rec.record_event("error", {"stage": "ws_loop", "error": str(exc)}, t_frame=sess.frame_idx)
        print(f"[RUN {rec.run_id}] ERROR: {exc}", flush=True)
        try:
            await safe_send({"type": "error", "error": str(exc)})
        except Exception:
            pass
    finally:
        await cancel_all_tool_jobs("WS_DISCONNECT")
        for t_bg in list(bg_tasks):
            t_bg.cancel()
        summary = rec.finish(end_reason)
        print(
            f"[RUN {rec.run_id}] ws_live CLOSED ({end_reason}) frames={summary.get('audio',{}).get('total_frames')} "
            f"dur={summary.get('duration_s')}s decisions={summary.get('counts',{}).get('arbiter_events')} "
            f"tools={summary.get('counts',{}).get('tool_exec_done')} replies={summary.get('counts',{}).get('assistant_replies')}",
            flush=True,
        )


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--config", default="/content/m0_model.yaml")
    ap.add_argument("--checkpoint", default="/content/weights/AmphionLive-1.0-9B-unmerged")
    ap.add_argument("--m2-dir", default="/content/drive/MyDrive/pa9b/v4_2_run/m2")
    ap.add_argument("--group", default="G1")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    global ENGINE
    ENGINE = PA9BLiveEngine(
        amphion_root=Path(args.amphion_root),
        config_path=Path(args.config),
        checkpoint_dir=Path(args.checkpoint),
        m2_dir=Path(args.m2_dir),
        group=args.group,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
