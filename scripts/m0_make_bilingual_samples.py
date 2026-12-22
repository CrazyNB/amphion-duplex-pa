#!/usr/bin/env python3
"""Generate bilingual CN / EN / Code-Switch diagnostic WAV clips (16kHz mono) for M0 Probe 2."""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from pathlib import Path

CLIPS = [
    # Mandarin (4)
    {"id": "zh_01_scope_stop_talk", "lang": "zh", "voice": "zh-CN-XiaoxiaoNeural", "text": "先别说了，继续查明天上海飞北京的航班。"},
    {"id": "zh_02_homophone_names", "lang": "zh", "voice": "zh-CN-YunxiNeural", "text": "把周报发给陈晨，别发给陈辰，下午三点前发出。"},
    {"id": "zh_03_numbers_revise", "lang": "zh", "voice": "zh-CN-XiaoyiNeural", "text": "把客厅空调调到二十四度，不对，改成二十六度，风速自动。"},
    {"id": "zh_04_high_risk_cancel", "lang": "zh", "voice": "zh-CN-YunjianNeural", "text": "等一下，刚才那笔转账先别提交，把日程保留就行。"},
    # English (4)
    {"id": "en_01_scope_keep_talk", "lang": "en", "voice": "en-US-AriaNeural", "text": "Keep talking, but don't send the email to Emma yet."},
    {"id": "en_02_names_revise", "lang": "en", "voice": "en-US-GuyNeural", "text": "Cancel the draft to Emma and send it to Emily Chen instead, keep the calendar unchanged."},
    {"id": "en_03_numbers_fifteen_fifty", "lang": "en", "voice": "en-US-JennyNeural", "text": "Set the reminder for fifteen minutes, sorry, fifty minutes from now."},
    {"id": "en_04_backchannel_no_auth", "lang": "en", "voice": "en-GB-RyanNeural", "text": "Uh-huh, go on, wait before you delete anything."},
    # Code-switching CN-EN (4)
    {"id": "mix_01_core_case", "lang": "mix", "voice": "zh-CN-XiaoxiaoNeural", "text": "Keep talking，邮件先别发给 Emma，改给 Emily，航班继续查。"},
    {"id": "mix_02_temp_switch", "lang": "mix", "voice": "zh-CN-YunxiNeural", "text": "Set it to twenty-four，不对，改成二十六度。"},
    {"id": "mix_03_schedule_switch", "lang": "mix", "voice": "zh-CN-XiaoyiNeural", "text": "帮我把下周五 at half past four 的 meeting 改到周一上午十点。"},
    {"id": "mix_04_reply_lang_pref", "lang": "mix", "voice": "zh-CN-YunjianNeural", "text": "用中文回答，please look up my flight from Shanghai to Beijing tomorrow."},
]


async def synth_all(out_dir: Path):
    import edge_tts

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in CLIPS:
        mp3_path = out_dir / f"{item['id']}.mp3"
        wav_path = out_dir / f"{item['id']}.wav"
        if not wav_path.is_file():
            comm = edge_tts.Communicate(item["text"], item["voice"])
            await comm.save(str(mp3_path))
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                check=True,
            )
            mp3_path.unlink(missing_ok=True)
        manifest.append({**item, "wav": str(wav_path)})
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Generated {len(manifest)} bilingual clips -> {manifest_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/content/m0_audio")
    args = p.parse_args()
    asyncio.run(synth_all(Path(args.out_dir)))
