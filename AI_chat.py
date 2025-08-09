# streamlit_app.py
import base64, os, time, threading, requests, streamlit as st
from openai import OpenAI
from streamlit_chat import message

# ---------- 页面配置 ----------
st.set_page_config(page_title="AI对话", layout="centered")

# ---------- 侧边栏：Token 输入 & 验证 ----------
with st.sidebar:
    st.title("🔑 登录 ModelScope")
    token = st.text_input(
        "ModelScope Token（形如 ms-xxxxx）",
        type="password",
        help="在 https://modelscope.cn/my/myaccesstoken 获取"
    )
    if st.button("验证并保存"):
        if not token.strip():
            st.error("Token 不能为空")
            st.stop()
        # 简单验证：调用 /v1/models
        try:
            r = requests.get(
                "https://api-inference.modelscope.cn/v1/models",
                headers={"Authorization": f"Bearer {token}"},
                timeout=8
            )
            r.raise_for_status()
            st.session_state["token_ok"] = True
            st.session_state["token"] = token
            st.success("✅ Token 有效，已保存到 Session")
            st.rerun()
        except Exception as e:
            st.error(f"验证失败：{e}")
            st.info("可能是网络、Token 错误或 https://api-inference.modelscope.cn/v1 暂时无法访问，请检查并重试。")
    if not st.session_state.get("token_ok"):
        st.stop()

# ---------- 已验证，初始化 OpenAI Client ----------
client = OpenAI(
    base_url="https://api-inference.modelscope.cn/v1",
    api_key=st.session_state["token"]
)

if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = []

# ---------- 工具 ----------
def encode_image(img_bytes):
    return f"data:image/jpeg;base64,{base64.b64encode(img_bytes.read()).decode()}"

def describe_image(img_bytes):
    img_uri = encode_image(img_bytes)
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "请用中文详细描述这张图片"},
            {"type": "image_url", "image_url": {"url": img_uri}}
        ]}], stream=False)
    return resp.choices[0].message.content

def text_generate(messages, buffer):
    collected = ""
    for chunk in client.chat.completions.create(
        model="Qwen/Qwen3-235B-A22B-Instruct-2507",
        messages=messages, stream=True
    ):
        collected += chunk.choices[0].delta.content or ""
        buffer.append(collected)
    buffer.append("__FINISHED__")

@st.cache_data(show_spinner=False)
def gen_follow_up_questions(ctx_text: str):
    sys_prompt = (
        "你是出题助手。请基于下面的对话内容，为用户生成“用户接下来可能会问”的3个问题。\n"
        "要求：\n"
        "1. 每个问题6~15个字；\n"
        "2. 问题之间用换行符隔开；\n"
        "3. 不要编号、不要解释、不要前缀；\n"
        "4. 必须严格生成3个问题。\n\n"
        f"对话内容：\n{ctx_text}"
    )
    resp = client.chat.completions.create(
        model="Qwen/Qwen3-235B-A22B-Instruct-2507",
        messages=[{"role": "user", "content": sys_prompt}],
        stream=False, max_tokens=120, temperature=0.7
    )
    lines = [l.strip() for l in resp.choices[0].message.content.splitlines() if l.strip()]
    while len(lines) < 3:
        lines.append("能再详细点吗？")
    return lines[:3]

# ---------- 渲染历史 ----------
for m in st.session_state.ai_messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("image"):
            st.image(m["image"])

# ---------- 推荐问题按钮 ----------
if st.session_state.get("follow_up_questions"):
    questions = st.session_state.follow_up_questions
    st.write("💡 你可能还想问：")
    cols = st.columns(3)
    for idx, q in enumerate(questions):
        if cols[idx].button(q, key=f"fq_{idx}", use_container_width=True):
            # 临时保存，下一轮自动发送
            st.session_state["send_next"] = q

# ---------- 正常输入 ----------
prompt = st.chat_input(
    "说点什么，或者传张图……",
    accept_file=True,
    file_type=["jpg", "jpeg", "png"]
)

# 如果用户点了推荐问题，自动填充
if st.session_state.pop("send_next", None):
    prompt = type("Prompt", (), {"text": q, "files": []})()

if prompt:
    user_text = prompt.text or ""
    user_img = prompt.files[0] if getattr(prompt, "files", None) else None

    # 立即显示用户消息
    st.session_state.ai_messages.append(
        {"role": "user", "content": user_text or "📷 上传了一张图", "image": user_img}
    )
    with st.chat_message("user"):
        st.write(user_text or "📷 上传了一张图")
        if user_img:
            st.image(user_img)

    openai_msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.ai_messages
        if m["content"] != "📷 上传了一张图"
    ]

    # 侧边栏进度条
    with st.sidebar:
        progress_bar = st.progress(0, "AI 思考中 …")
    buffer = []

    # 识别图片
    if user_img:
        with st.chat_message("assistant"):
            with st.spinner("正在识别图片…"):
                img_desc = describe_image(user_img)
            st.write("🖼️ 图片描述：", img_desc)
            st.session_state.ai_messages.append(
                {"role": "assistant", "content": f"🖼️ 图片描述：{img_desc}"})
            openai_msgs.append({"role": "assistant", "content": f"图片描述：{img_desc}"})

    # 启动生成线程
    threading.Thread(target=text_generate, args=(openai_msgs, buffer), daemon=True).start()

    # 实时展示
    with st.chat_message("assistant"):
        placeholder = st.empty()
        for pct in range(100):
            if buffer:
                break
            progress_bar.progress(pct + 1)
            time.sleep(0.015)
        while True:
            if buffer:
                latest = buffer[-1]
                if latest == "__FINISHED__":
                    break
                placeholder.markdown(latest)
            time.sleep(0.05)
        final = buffer[-2]
        placeholder.markdown(final)
        st.session_state.ai_messages.append({"role": "assistant", "content": final})

    progress_bar.empty()

    # 为下一轮准备推荐问题
    ctx_for_q = "\n".join([f"{m['role']}: {m['content']}" for m in openai_msgs[-4:]])
    st.session_state.follow_up_questions = gen_follow_up_questions(ctx_for_q)
    st.rerun()