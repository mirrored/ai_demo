# __init__.py
from model.base import BaseLLM
from model.glm import GLMModel
from model.factory import ModelFactory

# 注册GLM模型
ModelFactory.register_model('glm', GLMModel)
ModelFactory.register_model('glm4', GLMModel)
ModelFactory.register_model('zhipu', GLMModel)

__all__ = ['BaseLLM', 'GLMModel', 'ModelFactory']