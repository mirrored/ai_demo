PAIR_SYMBOLS = {
    '“': '”', '‘': '’', '「': '」', '『': '』',
    '（': '）', '〔': '〕', '［': '］', '【': '】',
    '《': '》',
    '(': ')', '[': ']', '{': '}', '<': '>',
    '"': '"', "'": "'",
}

# 句尾符号起始集合（含省略号点）
END_START = set("。！？!?…")


def split_stream_text(buffer: str):
    """
    终极版流式分句器：
    - 支持所有配对符号
    - 支持中文省略号“……”
    - 支持连续句尾符号“？！”，“!!”，“……!”
    - 正确处理换行符/空格导致的段落换句
    """

    sentences = []
    tmp = ""
    stack = []

    i = 0
    n = len(buffer)

    while i < n:
        ch = buffer[i]
        tmp += ch

        # ===== 1. 左符号入栈 =====
        if ch in PAIR_SYMBOLS and PAIR_SYMBOLS[ch] != ch:
            stack.append(PAIR_SYMBOLS[ch])
            i += 1
            continue

        # ===== 2. 对称符号处理 =====
        if ch in PAIR_SYMBOLS and PAIR_SYMBOLS[ch] == ch:
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                stack.append(ch)
            i += 1
            continue

        # ===== 3. 右符号出栈 =====
        if stack and ch == stack[-1]:
            stack.pop()
            i += 1
            continue

        # ===== 4. 在栈为空时检测句尾 =====
        if not stack and ch in END_START:

            # 识别连续句尾符号（例如：？！、!!、……）
            j = i + 1
            while j < n and buffer[j] in END_START:
                tmp += buffer[j]
                j += 1

            # 截至此处（包括连续符号）视为完整句子结束
            sentences.append(tmp.strip())
            tmp = ""
            i = j
            continue

        # ===== 5. 遇到换行符且不在括号内 → 分句 =====
        if not stack and ch in "\r\n":
            if tmp.strip():
                sentences.append(tmp.strip())
                tmp = ""
            i += 1
            continue

        i += 1

    return sentences, tmp
