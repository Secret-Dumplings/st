import streamlit as st
import pandas as pd
st.title("智障词典")

with open("words_space.txt", encoding="utf-8") as f:
    word_list = f.read().split("\n")
with open("check_out_times.txt", encoding="utf-8") as f:
    time_list = f.read().split("\n")
times_disk = {}
for i in range(len(time_list)):
    time_list[i] = time_list[i].split("#")
    times_disk[time_list[i][0]] = int(time_list[i][1])

prompt = st.chat_input("请输入英文或中文关键词")

word_dict = {}
reverse_list = []

if prompt:
    for line in word_list:
        if not line.strip():
            continue
        parts = line.split("#")
        if len(parts) < 3:
            continue
        word_dict[parts[1]] = parts[2]  # 英文 -> 中文
        reverse_list.append((parts[2], parts[1]))  # 中文 -> 英文，保留所有

    # 英文查中文
    if prompt in word_dict:
        if prompt in times_disk:
            times_disk[prompt] = times_disk[prompt] + 1
        else:
            times_disk[prompt] = 1
        info = {"查询结果": {"英文": [prompt], "中文": [word_dict[prompt]], "查询次数": [str(times_disk[prompt])]}}
    else:
        # 中文查英文（模糊匹配）
        matches = [en for cn, en in reverse_list if prompt in cn]
        if matches:
            time = []
            for i in matches:
                if i in times_disk:
                    times_disk[i] = times_disk[i] + 1
                else:
                    times_disk[i] = 1
                time.append(str(times_disk[i]))
            info = {"查询结果": {"中文关键词": [prompt], "匹配的英文": matches, "查询次数": time}}
        else:
            info = {"查询结果": {"提示": [f"未找到与 '{prompt}' 相关的词条"]}}
    with open("check_out_times.txt", "w", encoding="utf-8") as f:
        message = ""
        for k, v in times_disk.items():
            message += str(k) + "#" + str(v) + "\n"
        message = message[:-1]
        f.write(message)
    st.write(pd.DataFrame(info))
