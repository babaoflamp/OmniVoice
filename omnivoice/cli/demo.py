#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  Han Zhu)
"""
Gradio demo for OmniVoice — Aurora Indigo Full Edition
"""

import argparse
import json
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import gradio as gr
import numpy as np
import soundfile as sf
import torch

from omnivoice import OmniVoice, OmniVoiceGenerationConfig
from omnivoice.utils.lang_map import LANG_NAMES, lang_display_name


# ── Voice Library ──────────────────────────────────────────────────────────────

VOICE_DIR = Path.home() / ".omnivoice" / "voices"
VOICE_INDEX = VOICE_DIR / "index.json"


def _ensure_voice_dir():
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    if not VOICE_INDEX.exists():
        VOICE_INDEX.write_text("[]", encoding="utf-8")


def load_voices() -> List[dict]:
    _ensure_voice_dir()
    try:
        return json.loads(VOICE_INDEX.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_voices(voices: List[dict]):
    _ensure_voice_dir()
    VOICE_INDEX.write_text(json.dumps(voices, ensure_ascii=False, indent=2), encoding="utf-8")


def add_voice(name: str, ref_audio_src: str, generated_audio: np.ndarray, sampling_rate: int, language: str) -> dict:
    _ensure_voice_dir()
    vid = str(uuid.uuid4())[:8]
    ref_dst = VOICE_DIR / f"{vid}_ref.wav"
    gen_dst = VOICE_DIR / f"{vid}_gen.wav"
    shutil.copy2(ref_audio_src, ref_dst)
    sf.write(str(gen_dst), generated_audio, sampling_rate)
    record = {
        "id": vid,
        "name": name.strip() or f"Voice {vid}",
        "ref_audio": str(ref_dst),
        "gen_audio": str(gen_dst),
        "language": language or "Auto",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    voices = load_voices()
    voices.append(record)
    save_voices(voices)
    return record


def delete_voice(vid: str):
    voices = load_voices()
    voices = [v for v in voices if v["id"] != vid]
    save_voices(voices)
    for suffix in ("_ref.wav", "_gen.wav"):
        p = VOICE_DIR / f"{vid}{suffix}"
        if p.exists(): p.unlink()


def voice_choices() -> List[str]:
    return ["없음 (사용 안 함)"] + [f"{v['name']}  [{v['id']}]" for v in load_voices()]


def _parse_voice_choice(choice: str) -> Optional[str]:
    if not choice or choice.startswith("없음"): return None
    if "[" in choice: return choice.split("[")[-1].rstrip("]")
    return None


def get_voice_by_id(vid: str) -> Optional[dict]:
    for v in load_voices():
        if v["id"] == vid: return v
    return None


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_best_device():
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


_ALL_LANGUAGES = ["Auto"] + sorted(lang_display_name(n) for n in LANG_NAMES)

_CATEGORIES = {
    "성별 (Gender)": ["Male / 남성", "Female / 여성"],
    "나이 (Age)": ["Child / 어린이", "Teenager / 청소년", "Young Adult / 청년", "Middle-aged / 중년", "Elderly / 노년"],
    "목소리 톤 (Pitch)": ["Very Low Pitch", "Low Pitch", "Moderate Pitch", "High Pitch", "Very High Pitch"],
    "스타일 (Style)": ["Whisper / 속삭임"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="omnivoice-demo")
    parser.add_argument("--model", default="k2-fsa/OmniVoice")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ip", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", default=False)
    parser.add_argument("--no-asr", action="store_true", default=False)
    return parser


def build_demo(model: OmniVoice, checkpoint: str, generate_fn=None) -> tuple:
    sampling_rate = model.sampling_rate

    def _gen_core(text, language, ref_audio, instruct, num_step, speed, mode, ref_text=None):
        if not text or not text.strip(): return None, "텍스트를 입력해주세요!"
        gen_config = OmniVoiceGenerationConfig(num_step=int(num_step or 32), guidance_scale=2.0, denoise=True, preprocess_prompt=True, postprocess_output=True)
        lang = language if (language and language != "Auto") else None
        kw = dict(text=text.strip(), language=lang, generation_config=gen_config, speed=float(speed or 1.0))
        if mode == "clone":
            if not ref_audio: return None, "오디오 파일을 올려주세요!"
            active_ref_text = ref_text
            if not active_ref_text and hasattr(model, "transcribe"):
                try: active_ref_text = model.transcribe(ref_audio)
                except: pass
            kw["voice_clone_prompt"] = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=active_ref_text)
        if instruct: kw["instruct"] = instruct.strip()
        try:
            audio = model.generate(**kw)
            waveform = (audio[0] * 32767).astype(np.int16)
            return (sampling_rate, waveform), "완료!"
        except Exception as e: return None, f"오류: {e}"

    _gen = generate_fn if generate_fn is not None else _gen_core

    def _vc_asr(ref_audio):
        if not ref_audio: return "오디오를 업로드하세요."
        if not hasattr(model, "transcribe"): return "ASR 모델이 로드되지 않았습니다."
        try: return model.transcribe(ref_audio)
        except Exception as e: return f"ASR 상세 오류: {e}"

    def _render_lib():
        voices = load_voices()
        if not voices: return '<div style="text-align:center; padding:40px; color:#64748b">라이브러리가 비어 있습니다.</div>'
        html = '<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap:16px">'
        for v in reversed(voices):
            html += f'<div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.05); padding:16px; border-radius:16px"><div style="font-weight:600; color:#f1f5f9">{v["name"]}</div><div style="font-size:0.7rem; color:#64748b; margin-top:4px">ID: {v["id"]}</div></div>'
        return html + '</div>'

    theme = gr.themes.Base(
        primary_hue="violet", secondary_hue="violet", neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
        radius_size=gr.themes.sizes.radius_lg,
    ).set(
        body_background_fill="#0b0e14", body_text_color="#f8fafc",
        block_background_fill="rgba(30, 41, 59, 0.4)", block_border_color="rgba(255, 255, 255, 0.08)",
        input_background_fill="rgba(15, 23, 42, 0.6)", button_primary_background_fill="linear-gradient(135deg, #6366f1, #8b5cf6)",
    )

    css = """
    .gradio-container { background: #0b0e14 !important; background-image: radial-gradient(circle at 0% 0%, rgba(99, 102, 241, 0.15) 0%, transparent 50%), radial-gradient(circle at 100% 100%, rgba(139, 92, 246, 0.1) 0%, transparent 50%) !important; }
    .ov-shell { max-width: 1200px; margin: 0 auto; padding: 40px 20px; }
    .ov-card { background: rgba(30, 41, 59, 0.4) !important; backdrop-filter: blur(20px); border: 1px solid rgba(255, 255, 255, 0.08); padding: 24px; border-radius: 24px; margin-bottom: 20px; }
    .ov-wordmark { font-weight: 800; font-size: 2.2rem; background: linear-gradient(135deg, #fff 30%, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    footer { display: none !important; }
    """

    with gr.Blocks(title="OmniVoice Studio") as demo:
        last_state = gr.State({"waveform": None, "ref_audio": None, "language": "Auto"})
        with gr.Column(elem_classes="ov-shell"):
            gr.HTML('<div style="margin-bottom:40px"><div class="ov-wordmark">OmniVoice Studio</div><div style="color:#64748b">Aurora Indigo Full Edition</div></div>')
            with gr.Tabs():
                with gr.TabItem("🎙 보이스 클론"):
                    with gr.Row():
                        with gr.Column():
                            with gr.Group(elem_classes="ov-card"):
                                vc_ref = gr.Audio(label="참조 오디오", type="filepath")
                                with gr.Row():
                                    vc_ref_txt = gr.Textbox(label="내용", scale=4)
                                    vc_asr = gr.Button("✨ 추출", scale=1)
                                vc_asr.click(fn=_vc_asr, inputs=vc_ref, outputs=vc_ref_txt)
                            with gr.Group(elem_classes="ov-card"):
                                vc_text = gr.Textbox(label="읽을 내용", lines=4)
                                vc_lang = gr.Dropdown(label="언어", choices=_ALL_LANGUAGES, value="Auto")
                                with gr.Accordion("⚙ 고급 설정", open=False):
                                    vc_sp = gr.Slider(0.5, 1.5, 1.0, step=0.05, label="속도")
                                    vc_ns = gr.Slider(4, 64, 32, step=1, label="품질 스텝")
                                vc_btn = gr.Button("생성하기", variant="primary")
                        with gr.Column():
                            with gr.Group(elem_classes="ov-card"):
                                vc_out = gr.Audio(label="결과", type="numpy")
                                vc_stat = gr.Textbox(label="상태", interactive=False)
                                with gr.Row():
                                    vc_name = gr.Textbox(label="보이스 이름", scale=3)
                                    vc_save = gr.Button("💾 저장", scale=1)
                                vc_save_stat = gr.Textbox(label="저장 상태", interactive=False)
                    
                    gr.HTML('<div style="margin:40px 0; border-top:1px solid rgba(255,255,255,0.1)"></div>')
                    gr.HTML('<div style="font-weight:700; font-size:1.2rem; color:#f1f5f9; margin-bottom:20px">📚 보이스 라이브러리 (최근 저장됨)</div>')
                    vc_lib_display = gr.HTML(_render_lib())
                    vc_refresh = gr.Button("🔄 목록 새로고침", variant="secondary")

                    def _vc_gen(t, l, r, ns, sp, rt):
                        res, st = _gen(t, l, r, None, ns, sp, "clone", ref_text=rt)
                        state = {"waveform": res[1].astype(np.float32)/32767.0 if res else None, "ref_audio": r, "language": l}
                        return res, st, state
                    vc_btn.click(fn=_vc_gen, inputs=[vc_text, vc_lang, vc_ref, vc_ns, vc_sp, vc_ref_txt], outputs=[vc_out, vc_stat, last_state])
                    def _vc_sv(n, s):
                        if s["waveform"] is None: return "결과가 없습니다.", gr.update()
                        try:
                            rec = add_voice(n or "Voice", s["ref_audio"], s["waveform"], sampling_rate, s["language"])
                            return f"✓ {rec['name']} 저장됨", _render_lib()
                        except Exception as e: return f"오류: {e}", gr.update()
                    vc_save.click(fn=_vc_sv, inputs=[vc_name, last_state], outputs=[vc_save_stat, vc_lib_display])
                    vc_refresh.click(fn=_render_lib, outputs=vc_lib_display)

                with gr.TabItem("✦ 보이스 디자인"):
                    with gr.Row():
                        with gr.Column():
                            with gr.Group(elem_classes="ov-card"):
                                vd_g = gr.Dropdown(label="성별", choices=["Auto"]+_CATEGORIES["성별 (Gender)"], value="Auto")
                                vd_a = gr.Dropdown(label="나이", choices=["Auto"]+_CATEGORIES["나이 (Age)"], value="Auto")
                                vd_v = gr.Dropdown(label="베이스 선택", choices=voice_choices(), value="없음 (사용 안 함)")
                                vd_text = gr.Textbox(label="읽을 내용", lines=4)
                                vd_btn = gr.Button("생성", variant="primary")
                        with gr.Column():
                            vd_out = gr.Audio(label="결과", type="numpy")
                            vd_stat = gr.Textbox(label="상태", interactive=False)
                    def _vd_fn(t, g, a, v_ch):
                        sel = [v for v in [g, a] if v != "Auto"]
                        ins = ", ".join([v.split(" / ")[0] for v in sel]) if sel else None
                        vid = _parse_voice_choice(v_ch)
                        ref = get_voice_by_id(vid)["ref_audio"] if vid else None
                        return _gen(t, "Auto", ref, ins, 32, 1.0, mode="clone" if ref else "design")
                    vd_btn.click(fn=_vd_fn, inputs=[vd_text, vd_g, vd_a, vd_v], outputs=[vd_out, vd_stat])

                with gr.TabItem("📚 라이브러리"):
                    with gr.Row():
                        with gr.Column():
                            lb_v = gr.Dropdown(label="보이스 선택", choices=voice_choices(), value="없음 (사용 안 함)")
                            lb_del = gr.Button("🗑 삭제", variant="secondary")
                        with gr.Column():
                            lb_ref_a = gr.Audio(label="참조 음성", interactive=False)
                            lb_gen_a = gr.Audio(label="생성 샘플", interactive=False)
                    def _lb_select(ch):
                        vid = _parse_voice_choice(ch)
                        if not vid: return None, None
                        v = get_voice_by_id(vid)
                        return (v["ref_audio"] if v else None), (v["gen_audio"] if v else None)
                    lb_v.change(fn=_lb_select, inputs=lb_v, outputs=[lb_ref_a, lb_gen_a])
                    def _lb_del(ch):
                        vid = _parse_voice_choice(ch)
                        if not vid: return gr.update()
                        delete_voice(vid)
                        return gr.update(choices=voice_choices(), value="없음 (사용 안 함)")
                    lb_del.click(fn=_lb_del, inputs=lb_v, outputs=lb_v)

    return demo, theme, css


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = build_parser()
    args = parser.parse_args(argv)
    device = args.device or get_best_device()
    
    print(f"모델 로딩 중 (장치: {device})... 메모리를 최적화합니다.")
    # 메모리 부족 방지를 위해 로딩 전 캐시 비우기
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model = OmniVoice.from_pretrained(
        args.model, 
        device_map=device, 
        dtype=torch.float16, 
        load_asr=not args.no_asr
    )
    
    demo, theme, css = build_demo(model, args.model)
    demo.queue().launch(server_name=args.ip, server_port=args.port, share=args.share, theme=theme, css=css)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
