# deepseek_model.py
import os
from typing import List, Dict, Any, Optional
from openai import OpenAI
from openai.types.chat import ChatCompletionChunk
from model.base import BaseLLM


class DeepSeekModel(BaseLLM):
    """DeepSeek模型实现（基于官方OpenAI SDK）"""
    
    def __init__(self, 
                 model_name: str = 'deepseek-chat',
                 system_prompt: str = "你是一个有用的助手",
                 temperature: float = 0.7,
                 max_tokens: int = 2000,
                 timeout: int = 30,
                 base_url: str = 'https://api.deepseek.com'):
        """
        初始化DeepSeek模型
        
        Args:
            model_name: 模型名称，默认 'deepseek-chat'
            system_prompt: 系统提示词
            temperature: 温度参数
            max_tokens: 最大token数
            timeout: 请求超时时间（秒）
            base_url: API基础URL
        """
        super().__init__(model_name, system_prompt, temperature, max_tokens)
        self.timeout = timeout
        self.base_url = base_url
        self.api_key_configured = False
        self.client = None
        
        try:
            self._initialize_client()
        except Exception as e:
            error_msg = f"DeepSeek模型初始化失败: {str(e)}"
            self._handle_error(error_msg, e)
    
    def _initialize_client(self):
        """使用官方OpenAI SDK初始化客户端"""
        try:
            # 从环境变量获取API密钥
            api_key = os.environ.get('DEEPSEEK_API_KEY')
            
            if not api_key:
                raise ValueError(
                    "未找到DeepSeek API密钥。请设置环境变量: DEEPSEEK_API_KEY\n"
                    "例如: export DEEPSEEK_API_KEY='your-api-key-here'"
                )
            
            # ✅ 使用与官方示例完全相同的初始化方式
            self.client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout
            )
            
            self.api_key_configured = True
            print(f"✅ DeepSeek客户端初始化成功 (使用OpenAI SDK v1.x)")
            
        except ImportError as e:
            raise ImportError(
                "请安装正确版本的OpenAI SDK: pip install 'openai>=1.0.0'\n"
                f"原始错误: {e}"
            )
        except Exception as e:
            self.api_key_configured = False
            raise Exception(f"初始化DeepSeek客户端失败: {str(e)}")
    
    def _create_completion(self, messages: List[Dict], stream: bool = True) -> Any:
        """创建DeepSeek补全请求（使用官方SDK）"""
        if not self.api_key_configured or not self.client:
            raise ValueError("DeepSeek客户端未正确初始化")
        
        try:
            # ✅ 使用与官方示例完全相同的API调用方式
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,  # 直接使用传入的消息列表
                temperature=self.temperature,
                #max_tokens=self.max_tokens,
                stream=stream  # 让SDK处理流式逻辑
            )
            
            return response
            
        except Exception as e:
            # 提供更友好的错误信息
            error_type = type(e).__name__
            
            if "authentication" in str(e).lower() or "401" in str(e):
                error_msg = "API认证失败，请检查DEEPSEEK_API_KEY环境变量"
            elif "rate limit" in str(e).lower() or "429" in str(e):
                error_msg = "请求频率超限，请稍后重试"
            elif "timeout" in str(e).lower():
                error_msg = f"请求超时 (timeout={self.timeout}s)"
            elif "Invalid URL" in str(e):
                error_msg = f"API地址配置错误: {self.base_url}"
            else:
                error_msg = f"API请求失败: {str(e)}"
            
            raise Exception(error_msg) from e
    
    def _extract_content_from_chunk(self, chunk: Any) -> str:
        """从流式响应的chunk中提取内容"""
        try:
            # ✅ 使用OpenAI SDK的标准类型
            if isinstance(chunk, ChatCompletionChunk):
                if chunk.choices and chunk.choices[0].delta.content:
                    return chunk.choices[0].delta.content or ""
            
            # 兼容其他可能的格式
            if hasattr(chunk, 'choices') and chunk.choices:
                choice = chunk.choices[0]
                if hasattr(choice, 'delta') and hasattr(choice.delta, 'content'):
                    content = choice.delta.content
                    return content if content is not None else ""
            
            return ""
            
        except Exception as e:
            error_msg = f"提取chunk内容失败: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    def _extract_content_from_response(self, response: Any) -> str:
        """从非流式响应中提取内容"""
        try:
            # ✅ 使用OpenAI SDK的标准类型
            if hasattr(response, 'choices') and response.choices:
                choice = response.choices[0]
                if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                    content = choice.message.content
                    return content if content is not None else ""
            
            return ""
            
        except Exception as e:
            error_msg = f"提取响应内容失败: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    def set_api_key(self, api_key: str):
        """动态设置API密钥（更新环境变量并重新初始化）"""
        if not api_key:
            raise ValueError("API密钥不能为空")
        
        # 更新环境变量
        os.environ['DEEPSEEK_API_KEY'] = api_key
        
        # 重新初始化客户端
        try:
            self.client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout
            )
            self.api_key_configured = True
            print("✅ DeepSeek API密钥已更新并重新初始化")
        except Exception as e:
            self.api_key_configured = False
            raise Exception(f"重新初始化客户端失败: {str(e)}")
    
    def test_connection(self) -> bool:
        """测试API连接是否正常"""
        try:
            print(f"🧪 测试DeepSeek API连接 (模型: {self.model_name})...")
            
            # 发送一个简单的测试请求
            test_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": "请回复'测试成功'，无需其他内容"}
                ],
                max_tokens=10,
                stream=False
            )
            
            content = self._extract_content_from_response(test_response)
            if content and "测试成功" in content:
                print(f"✅ DeepSeek API连接测试成功")
                return True
            else:
                print(f"⚠️  连接测试响应内容异常: '{content}'")
                return False
                
        except Exception as e:
            print(f"❌ DeepSeek API连接测试失败: {str(e)}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            'provider': 'DeepSeek',
            'model': self.model_name,
            'api_configured': self.api_key_configured,
            'base_url': self.base_url,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'timeout': self.timeout,
            'sdk': 'OpenAI v1.x'
        }


# 快速测试函数
def quick_test():
    """快速测试DeepSeek模型"""
    print("🚀 快速测试DeepSeek模型...")
    
    # 检查环境变量
    api_key = os.environ.get('DEEPSEEK_API_KEY')
    if not api_key:
        print("❌ 请先设置环境变量: export DEEPSEEK_API_KEY='your-api-key'")
        return
    
    print(f"✅ 找到API密钥 (前6位): {api_key[:6]}...")
    
    # 创建模型实例
    model = DeepSeekModel(
        model_name='deepseek-chat',
        system_prompt='你是一个AI助手',
        temperature=0.7
    )
    
    # 测试连接
    if model.test_connection():
        # 测试流式响应
        print("\n🧪 测试流式响应...")
        
        # 清空句子管理器
        model.sentence_manager.clear()
        
        # 进行流式提问
        response = model.ask("用一句话介绍你自己", stream=True)
        
        if response:
            print(f"\n✅ 测试成功！完整响应: {response}")
        else:
            print("❌ 流式响应返回为空")


if __name__ == "__main__":
    quick_test()