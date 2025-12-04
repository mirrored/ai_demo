# 使用示例: example.py
from factory import ModelFactory

# 创建GLM模型实例
model = ModelFactory.create_model(
    model_type='glm',
    model_name='glm-4.6',
    system_prompt='你是一个智者',
    temperature=0.8
)

# 设置参数
model.set_system_prompt('你是一个幽默的故事讲述者')
model.set_parameters(temperature=0.9, max_tokens=500)

# 提问并流式输出
response = model.ask('讲一个关于天真的有对话的小故事，两百字以内即可')

# 打印收集到的句子
model.print_sentences()

# 获取句子列表
sentences = model.get_sentences()
print(f"共收集到 {len(sentences)} 个句子")

# 非流式输出示例
print("\n=== 非流式输出示例 ===")
model2 = ModelFactory.create_model(
    model_type='glm',
    system_prompt='你是一个翻译助手'
)
response2 = model2.ask('将"Hello, world!"翻译成中文', stream=False)
print(f"翻译结果: {response2}")