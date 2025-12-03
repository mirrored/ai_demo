from zai import ZhipuAiClient

from sentence_manager import SentenceManager
from sentence_tokenizer import split_stream_text

client = ZhipuAiClient()

response = client.chat.completions.create(
    model='glm-4.6',
    messages=[
        {'role': 'system', 'content': '你是一个智者.'},
        {'role': 'user', 'content': '讲一个关于天真的有对话的小故事，两百字以内即可'},
    ],
    stream=True,
)

manager = SentenceManager()
buffer = ""  # 用于累积跨 chunk 的内容

for chunk in response:
    delta = chunk.choices[0].delta.content
    if not delta:
        continue

    print(delta, end='')  # 原本的流式输出

    # 累积到缓冲区
    buffer += delta

    # 分离出完整句子
    complete_sentences, buffer = split_stream_text(buffer)

    # 存入句子管理器
    for s in complete_sentences:
        manager.add(s)

# 如果最后 buffer 还有内容，也可以处理（可选）
if buffer.strip():
    manager.add(buffer.strip())


print("\n\n==== 收集到的句子 ====")
for i, s in enumerate(manager.get_all(), 1):
    print(f"{i}. {s}")
