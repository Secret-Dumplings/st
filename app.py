import streamlit as st

pages = {
    "推荐内容": [
        st.Page("game_give.py", title="游戏推荐"),
    ],
    "实用工具": [
        st.Page("photo_change.py", title="图像处理"),
        st.Page("AI_chat.py", title="AI对话"),
        st.Page("AI.py", title="AI生图"),
        st.Page("AI_dictionary.py", title="AI词典"),
        st.Page("music.py", title="音乐处理器"),
        st.Page("audio.py", title="音频识别"),
        # st.Page("audio_make.py", title="音频生成")

    ],
    "其他": [
        st.Page("message.py", title="反馈"),
    ],
}

pg = st.navigation(pages)
pg.run()