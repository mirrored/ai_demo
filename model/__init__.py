# __init__.py
from model.base import BaseLLM
from model.glm import GLMModel
from model.deepseek import DeepSeekModel
from model.factory import ModelFactory

# 注册GLM模型
ModelFactory.register_model('glm', GLMModel)
ModelFactory.register_model('glm4', GLMModel)
ModelFactory.register_model('zhipu', GLMModel)
ModelFactory.register_model('deepseek', DeepSeekModel)
ModelFactory.register_model('ds', DeepSeekModel)

__all__ = ['BaseLLM', 'GLMModel', 'ModelFactory']