# streamlit_app.py
# -*- coding: utf-8 -*-
import importlib
import os
import sys
import subprocess
import streamlit as st
from audiorecorder import audiorecorder
import numpy as np
import datetime
import uuid
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
# import emoji
import pydub
import librosa
import tempfile
import zipfile

# -------------------- 初始化 --------------------
# 1. 设置页面
st.set_page_config(page_title="FunASR 实时录音", layout="wide")

# # 2. 检查并自动安装缺失库
# required = ["streamlit-audiorecorder", "librosa"]
# for pkg in required:
#     if importlib.util.find_spec(pkg.replace("-", "_")) is None:
#         subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "--index-url", "https://mirrors.aliyun.com/pypi/simple/"])

# 3. 配置 ffmpeg
ffmpeg_path = r"C:\ffmpeg-2025-08-07-git-fa458c7243-full_build\bin\ffmpeg.exe"  # 按需修改
os.environ["PATH"] += os.pathsep + os.path.dirname(ffmpeg_path)
pydub.AudioSegment.ffmpeg = ffmpeg_path

# 4. 缓存加载模型（避免每次 rerun 都重载）
@st.cache_resource(show_spinner="正在加载 FunASR 模型 …")
def load_asr_model():
    model_dir = "iic/SenseVoiceSmall"
    return AutoModel(
        model=model_dir,
        trust_remote_code=True,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device="cuda:0",
    )

model = load_asr_model()

# -------------------- 全局变量 --------------------
EMOJI_MAP = {
    "😊": "(高兴)",
    "😡": "(愤怒/兴奋)",
    "😔": "(悲伤)",
    "😀": "(笑声)",
    "🎼": "(音乐)",
    "👏": "(掌声)",
    "🤧": "(咳嗽和打喷嚏)",
    "😭": "(哭泣)"
}
OUTPUT_DIR = datetime.datetime.now().strftime("output\AUDIO_DIR_%Y%m%d_%H%M%S")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- 侧边栏 --------------------
with st.sidebar:
    st.header("⚙️ 设置")
    rec_seconds = st.slider("录音时长 (秒)", 1, 30, 10)
    gain_db = st.slider("增益 (dB)", 0, 40, 30)
    st.write("---")
    st.info("点击「开始/停止录音」即可。文件自动保存到下方目录。")
    st.write(OUTPUT_DIR)

# -------------------- 主界面 --------------------
st.title("🎤 FunASR 实时录音 + 识别")
st.markdown("点击录音按钮，停止后自动识别并显示文本。支持多次录音，可一键打包下载。")
st.markdown("项目基础来源https://github.com/Secret-Dumplings/Recording_recognition/")

# 录音组件
audio = audiorecorder("点击开始录音", "点击停止")
if len(audio) > 0:
    # 生成文件名
    timestamp = datetime.datetime.now().strftime("%H%M%S")
    file_name = f"rec_{timestamp}.wav"
    wav_path = os.path.join(OUTPUT_DIR, file_name)

    # 导出 wav
    audio.export(wav_path, format="wav")

    # 应用增益
    seg = pydub.AudioSegment.from_wav(wav_path)
    seg = seg.apply_gain(gain_db)
    seg.export(wav_path, format="wav")

    # 识别
    with st.spinner("识别中 …"):
        res = model.generate(
            input=wav_path,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        if res and isinstance(res, list) and len(res) > 0:
            full_text = " ".join([seg["text"] for seg in res])
            full_text = rich_transcription_postprocess(full_text)
            # 替换/清除 emoji
            for e, d in EMOJI_MAP.items():
                full_text = full_text.replace(e, d)
            full_text = "".join(c for c in full_text if True)
        else:
            full_text = ""

    # 保存文本
    txt_path = os.path.join(OUTPUT_DIR, f"{file_name}.txt")
    with open(txt_path, "w", encoding="utf-8-sig") as f:
        f.write(full_text)

    # 显示
    st.success("完成！")
    st.audio(wav_path)
    st.text_area("识别结果", full_text, height=200)

# 下载打包
all_wavs = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".wav")])
if all_wavs:
    if st.button("📦 打包下载所有录音 + 文本"):
        zip_path = os.path.join(OUTPUT_DIR, "all_files.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for f in os.listdir(OUTPUT_DIR):
                zf.write(os.path.join(OUTPUT_DIR, f), f)
        with open(zip_path, "rb") as f:
            st.download_button(
                label="⬇️ 点击下载",
                data=f.read(),
                file_name=f"{OUTPUT_DIR}.zip",
                mime="application/zip"
            )