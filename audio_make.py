import os, sys, tempfile, time
import streamlit as st
import torchaudio
import torch
from modelscope import snapshot_download
sys.path.append('third_party/Matcha-TTS')
from CosyVoice.cli.cosyvoice import CosyVoice2
from CosyVoice.utils.file_utils import load_wav

MODEL_ID = 'iic/CosyVoice2-0.5B'
MODEL_DIR = 'pretrained_models/CosyVoice2-0.5B'

@st.cache_resource(show_spinner="正在加载模型……")
def load_model():
    if not os.path.exists(MODEL_DIR):
        with st.spinner("首次启动，正在下载模型（约 1 GB）…"):
            snapshot_download(MODEL_ID, local_dir=MODEL_DIR)
    return CosyVoice2(MODEL_DIR, load_jit=False, load_trt=False, fp16=False)

st.set_page_config(page_title="CosyVoice2 Demo", layout="centered")
st.title("🎤 CosyVoice2-0.5B Streamlit 体验")
st.markdown("支持 zero-shot、cross-lingual、instruct 三种推理模式。")

model = load_model()

mode = st.selectbox("选择推理模式",
                    ["zero-shot 克隆", "cross-lingual 跨语种", "instruct 方言/情感"])

prompt_wav = st.file_uploader("上传提示音频（16 kHz wav）", type=["wav"])
text = st.text_area("输入待合成文本", max_chars=512)

with st.expander("可选：instruct 指令"):
    instruct = st.text_input("方言/情感指令（仅 instruct 模式有效）", placeholder="用四川话说这句话")

if st.button("合成", type="primary"):
    if not prompt_wav or not text:
        st.error("请上传提示音频并填写文本！")
        st.stop()

    # 将上传文件保存为临时 wav
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(prompt_wav.read())
        prompt_path = f.name

    prompt_speech = load_wav(prompt_path, 16000).to(model.device)

    with st.spinner("合成中……"):
        start = time.time()
        if mode == "zero-shot 克隆":
            it = model.inference_zero_shot(text, text, prompt_speech, stream=False)
        elif mode == "cross-lingual 跨语种":
            it = model.inference_cross_lingual(text, prompt_speech, stream=False)
        else:  # instruct
            it = model.inference_instruct2(text, instruct or "", prompt_speech, stream=False)

        result = next(it)
        audio = result['tts_speech'].cpu()
        cost = time.time() - start

    st.success(f"合成完成，耗时 {cost:.1f} 秒")
    st.audio(audio.numpy(), sample_rate=model.sample_rate)

    # 提供下载
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        torchaudio.save(f.name, audio, model.sample_rate)
        with open(f.name, "rb") as wav_file:
            st.download_button("⬇️ 下载音频", wav_file, file_name="cosyvoice2.wav")