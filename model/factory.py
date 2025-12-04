# model_factory.py
from typing import Dict, Type
from model.base import BaseLLM


class ModelFactory:
    """模型工厂类"""
    
    _models: Dict[str, Type[BaseLLM]] = {}
    
    @classmethod
    def register_model(cls, model_type: str, model_class: Type[BaseLLM]):
        """注册模型类"""
        cls._models[model_type.lower()] = model_class
    
    @classmethod
    def create_model(cls, 
                    model_type: str = 'glm',
                    model_name: str = 'glm-4.6',
                    system_prompt: str = "你是一个有用的助手",
                    temperature: float = 0.7,
                    max_tokens: int = 100000) -> BaseLLM:
        """
        创建模型实例
        
        Args:
            model_type: 模型类型 (如 'glm', 'openai' 等)
            model_name: 具体模型名称
            system_prompt: 系统提示词
            temperature: 温度参数
            max_tokens: 最大token数
            
        Returns:
            模型实例
        """
        model_type = model_type.lower()
        
        if model_type not in cls._models:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        model_class = cls._models[model_type]
        
        # 如果没有提供具体模型名称，使用默认值
        if model_name is None:
            if model_type == 'glm':
                model_name = 'glm-4.6'
            # 可以添加其他模型的默认名称
        
        return model_class(
            model_name=model_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )