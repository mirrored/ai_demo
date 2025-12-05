# model_factory.py
from typing import Dict, Type, Optional, Any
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
                    model_name: str = None,
                    system_prompt: str = "你是一个有用的助手",
                    temperature: float = 0.7,
                    max_tokens: int = 100000,
                    **kwargs) -> BaseLLM:
        """
        创建模型实例
        
        Args:
            model_type: 模型类型 ('glm', 'deepseek', 'openai' 等)
            model_name: 具体模型名称，如果为None则使用默认值
            system_prompt: 系统提示词
            temperature: 温度参数
            max_tokens: 最大token数
            **kwargs: 模型特定参数
            
        Returns:
            模型实例
        """
        model_type = model_type.lower()
        
        # 自动注册常见模型（如果尚未注册）
        cls._auto_register_models()
        
        if model_type not in cls._models:
            available_models = ', '.join(cls._models.keys())
            raise ValueError(f"不支持的模型类型: {model_type}。可用的模型: {available_models}")
        
        model_class = cls._models[model_type]
        
        # 设置默认模型名称
        if model_name is None:
            model_name = cls._get_default_model_name(model_type)
        
        # 根据模型类型传递特定参数
        model_kwargs = {
            'model_name': model_name,
            'system_prompt': system_prompt,
            'temperature': temperature,
            'max_tokens': max_tokens
        }
        
        # 添加模型特定的参数
        if model_type == 'deepseek':
            # DeepSeek特定参数
            model_kwargs.update({
                'timeout': kwargs.get('timeout', 30),
                'base_url': kwargs.get('base_url', 'https://api.deepseek.com'),
            })
            # 如果有API密钥，单独处理
            if 'api_key' in kwargs:
                # 需要特殊处理API密钥
                model_instance = model_class(**model_kwargs)
                model_instance.set_api_key(kwargs['api_key'])
                return model_instance
        
        elif model_type == 'glm':
            # GLM特定参数
            model_kwargs.update({
                'timeout': kwargs.get('timeout', 30),
            })
        
        # 其他模型特定参数可以在这里添加
        
        # 合并其他通用参数
        for key, value in kwargs.items():
            if key not in model_kwargs:  # 避免覆盖已设置的参数
                model_kwargs[key] = value
        
        return model_class(**model_kwargs)
    
    @classmethod
    def _get_default_model_name(cls, model_type: str) -> str:
        """获取默认模型名称"""
        defaults = {
            'glm': 'glm-4.6',
            'deepseek': 'deepseek-chat',
            'openai': 'gpt-3.5-turbo',
        }
        return defaults.get(model_type, 'unknown')
    
    @classmethod
    def _auto_register_models(cls):
        """自动注册可用的模型类"""
        # 避免重复注册
        if cls._models:
            return
        
        try:
            # 尝试注册GLM模型
            from model.glm import GLMModel
            cls.register_model('glm', GLMModel)
            print("✅ GLM模型已注册")
        except ImportError as e:
            print(f"⚠️  无法注册GLM模型: {e}")
        
        try:
            # 尝试注册DeepSeek模型
            from model.deepseek import DeepSeekModel
            cls.register_model('deepseek', DeepSeekModel)
            print("✅ DeepSeek模型已注册")
        except ImportError as e:
            print(f"⚠️  无法注册DeepSeek模型: {e}")
        
        # 可以添加更多模型...
        try:
            # 示例：尝试注册OpenAI模型
            # from model.openai import OpenAIModel
            # cls.register_model('openai', OpenAIModel)
            pass
        except ImportError:
            pass
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, Any]]:
        """获取所有可用模型的信息"""
        cls._auto_register_models()
        
        models_info = {}
        for model_type, model_class in cls._models.items():
            try:
                # 创建临时实例来获取模型信息
                temp_instance = model_class(
                    model_name=cls._get_default_model_name(model_type),
                    system_prompt="test",
                    temperature=0.7
                )
                
                # 获取模型特定信息
                if hasattr(temp_instance, 'get_model_info'):
                    info = temp_instance.get_model_info()
                else:
                    info = {
                        'class_name': model_class.__name__,
                        'default_model': cls._get_default_model_name(model_type),
                        'description': '通用大语言模型'
                    }
                
                models_info[model_type] = info
                
            except Exception as e:
                models_info[model_type] = {
                    'class_name': model_class.__name__,
                    'error': str(e),
                    'available': False
                }
        
        return models_info
    
    @classmethod
    def test_all_models(cls) -> Dict[str, bool]:
        """测试所有注册的模型连接"""
        cls._auto_register_models()
        
        results = {}
        for model_type in cls._models.keys():
            try:
                print(f"\n🧪 测试 {model_type} 模型连接...")
                
                # 使用默认参数创建模型
                model = cls.create_model(
                    model_type=model_type,
                    system_prompt="测试连接",
                    temperature=0.1,
                    max_tokens=100
                )
                
                # 测试连接
                if hasattr(model, 'test_connection'):
                    success = model.test_connection()
                else:
                    # 如果没有test_connection方法，尝试简单提问
                    response = model.ask("你好", stream=False)
                    success = bool(response and len(response) > 0)
                
                results[model_type] = success
                
                if success:
                    print(f"✅ {model_type} 连接测试成功")
                else:
                    print(f"❌ {model_type} 连接测试失败")
                    
            except Exception as e:
                results[model_type] = False
                print(f"❌ {model_type} 连接测试异常: {e}")
        
        return results


# 方便使用的函数
def create_model(model_type: str = 'glm', **kwargs) -> BaseLLM:
    """
    创建模型实例的快捷函数
    
    Args:
        model_type: 模型类型
        **kwargs: 模型参数
        
    Returns:
        模型实例
    """
    return ModelFactory.create_model(model_type, **kwargs)


def list_models():
    """列出所有可用的模型"""
    models_info = ModelFactory.get_available_models()
    
    if not models_info:
        print("没有可用的模型")
        return
    
    print("\n" + "="*50)
    print("可用模型列表:")
    print("="*50)
    
    for model_type, info in models_info.items():
        print(f"\n🔹 {model_type.upper()}:")
        for key, value in info.items():
            if key != 'class_name':
                print(f"   {key}: {value}")
    
    print("\n" + "="*50)


# 自动注册模型（导入时自动执行）
ModelFactory._auto_register_models()