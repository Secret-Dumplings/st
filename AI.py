# AI.py  最小修改版：用户自己填 API
import streamlit as st
import requests
import json
from PIL import Image
from io import BytesIO

st.set_page_config(page_title="🖼️AI文生图", layout="centered")

# ---------- 1. 让用户自己填 ----------
with st.sidebar:
    with st.expander("🔧 API 配置（点击展开/折叠）", expanded=True):
        api_url = st.text_input(
            "图片生成接口地址",
            value="https://api-inference.modelscope.cn/v1/images/generations"
        )
        model_id = st.text_input("模型名称", value="Rainwyu/DouBaoFlux")
        token = st.text_input("Token / API Key", type="password")

        if st.button("保存配置"):
            if not token.strip():
                st.error("Token 不能为空")
                st.stop()
            st.session_state["api_url"] = api_url
            st.session_state["model_id"] = model_id
            st.session_state["token"] = token
            st.success("✅ 配置已保存")
            st.rerun()

# 检查是否已配置
if "api_url" not in st.session_state:
    st.stop()

# ---------- 2. 主页面 ----------
st.title("🖼️AI文生图")
prompt = st.text_input("提示词", value="A golden cat")

if st.button("生成图片"):
    if not prompt.strip():
        st.error("提示词不能为空")
        st.stop()

    payload = {"model": st.session_state["model_id"], "prompt": prompt}
    headers = {
        "Authorization": f"Bearer {st.session_state['token']}",
        "Content-Type": "application/json"
    }

    with st.spinner("正在生成，请稍候..."):
        try:
            resp = requests.post(
                st.session_state["api_url"],
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                timeout=60
            )
            resp.raise_for_status()
            data = resp.json()

            img_url = data["images"][0]["url"]
            img_resp = requests.get(img_url, timeout=30)
            img_resp.raise_for_status()
            img = Image.open(BytesIO(img_resp.content))

            st.image(img, caption=prompt, use_container_width=True)

            buf = BytesIO()
            img.save(buf, format="JPEG")
            buf.seek(0)
            st.download_button(
                label="下载图片",
                data=buf,
                file_name="generated.jpg",
                mime="image/jpeg"
            )
        except Exception as e:
            st.error(f"出错了：{e}")