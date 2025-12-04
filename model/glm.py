# glm_model.py
from zai import ZhipuAiClient
from model.base import BaseLLM
from typing import List, Dict, Any
import traceback


class GLMModel(BaseLLM):
    """智谱GLM模型实现"""
    
    def __init__(self, 
                 model_name: str = 'glm-4.6',
                 system_prompt: str = "你是一个有用的助手，除非特别要求，否则尽量简短回答",
                 temperature: float = 0.7,
                 max_tokens: int = 100000,
                 timeout: int = 30):
        """
        初始化GLM模型
        
        Args:
            model_name: GLM模型名称
            system_prompt: 系统提示词
            temperature: 温度参数
            max_tokens: 最大token数
            timeout: 请求超时时间（秒）
        """
        super().__init__(model_name, system_prompt, temperature, max_tokens)
        self.timeout = timeout
        self.api_key_configured = False
        
        try:
            self._initialize_client()
        except Exception as e:
            error_msg = f"GLM模型初始化失败: {str(e)}"
            self._handle_error(error_msg, e)
    
    def _initialize_client(self):
        """初始化智谱AI客户端"""
        try:
            self.client = ZhipuAiClient()
            self.api_key_configured = True
            # 可以添加客户端健康检查
            if not hasattr(self.client, 'chat') or not hasattr(self.client.chat, 'completions'):
                raise ValueError("ZhipuAI客户端初始化异常，缺少必要属性")
                
        except ImportError:
            raise ImportError("未找到zai模块，请确保已安装智谱AI SDK")
        except Exception as e:
            self.api_key_configured = False
            raise Exception(f"初始化智谱AI客户端失败: {str(e)}")
    
    def _create_completion(self, messages: List[Dict], stream: bool = True) -> Any:
        """创建GLM补全请求"""
        if not self.api_key_configured:
            raise ValueError("GLM客户端未正确初始化，请检查API配置")
        
        try:
            # 构建请求参数
            params = {
                'model': self.model_name,
                'messages': messages,
                'temperature': self.temperature,
                'max_tokens': self.max_tokens,
                'stream': stream
            }
            
            # 如果有超时设置，可以在这里添加
            # 注意：具体实现取决于ZhipuAiClient是否支持timeout参数
            
            response = self.client.chat.completions.create(**params)
            
            # 检查响应有效性
            if response is None:
                raise ValueError("API返回空响应")
            
            # 如果是非流式响应，检查是否有错误
            if not stream:
                if hasattr(response, 'error'):
                    error_msg = getattr(response, 'error', {}).get('message', '未知错误')
                    raise Exception(f"API返回错误: {error_msg}")
            
            return response
            
        except Exception as e:
            # 根据错误类型提供更具体的错误信息
            error_type = type(e).__name__
            
            if error_type == 'AuthenticationError':
                error_msg = "API认证失败，请检查API密钥"
            elif error_type == 'RateLimitError':
                error_msg = "API调用频率超限，请稍后重试"
            elif error_type == 'TimeoutError':
                error_msg = f"请求超时 (timeout={self.timeout}s)"
            elif error_type == 'ConnectionError':
                error_msg = "网络连接失败，请检查网络设置"
            elif 'timeout' in str(e).lower():
                error_msg = f"请求超时，请检查网络或调整timeout参数"
            elif 'key' in str(e).lower() or 'auth' in str(e).lower():
                error_msg = "API密钥错误或未设置，请检查配置"
            else:
                error_msg = f"API请求失败: {str(e)}"
            
            # 重新抛出带有更好错误信息的异常
            raise Exception(error_msg) from e
    
    def _extract_content_from_chunk(self, chunk: Any) -> str:
        """从GLM chunk中提取内容"""
        try:
            if not chunk:
                return ""
            
            # 检查chunk是否有错误
            if hasattr(chunk, 'error'):
                error_msg = getattr(chunk, 'error', {}).get('message', '未知错误')
                raise Exception(f"流式响应中包含错误: {error_msg}")
            
            # 标准GLM响应格式
            if hasattr(chunk, 'choices') and chunk.choices:
                if hasattr(chunk.choices[0], 'delta') and hasattr(chunk.choices[0].delta, 'content'):
                    content = chunk.choices[0].delta.content
                    return content if content is not None else ""
            
            # 尝试其他可能的格式
            if hasattr(chunk, 'data'):
                # 某些SDK可能返回data属性
                return chunk.data
            
            # 如果是字符串直接返回
            if isinstance(chunk, str):
                return chunk
            
            # 尝试转换为字符串
            try:
                return str(chunk)
            except:
                return ""
                
        except Exception as e:
            error_msg = f"提取chunk内容失败: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    def _extract_content_from_response(self, response: Any) -> str:
        """从GLM响应中提取内容"""
        try:
            if not response:
                raise ValueError("响应为空")
            
            # 检查响应是否有错误
            if hasattr(response, 'error'):
                error_msg = getattr(response, 'error', {}).get('message', '未知错误')
                raise Exception(f"API返回错误: {error_msg}")
            
            # 标准GLM响应格式
            if hasattr(response, 'choices') and response.choices:
                if hasattr(response.choices[0], 'message') and hasattr(response.choices[0].message, 'content'):
                    content = response.choices[0].message.content
                    return content if content is not None else ""
            
            # 尝试其他可能的格式
            if hasattr(response, 'data'):
                return response.data
            
            # 如果是字符串直接返回
            if isinstance(response, str):
                return response
            
            # 尝试从响应中提取文本
            try:
                import json
                response_str = str(response)
                if 'content' in response_str:
                    # 简单尝试提取content字段
                    import re
                    match = re.search(r'"content":\s*"([^"]+)"', response_str)
                    if match:
                        return match.group(1)
            except:
                pass
            
            # 最后尝试转换为字符串
            try:
                return str(response)
            except:
                return ""
                
        except Exception as e:
            error_msg = f"提取响应内容失败: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    def test_connection(self) -> bool:
        """测试API连接是否正常"""
        try:
            # 发送一个简单的测试请求
            test_response = self._create_completion(
                messages=[
                    {'role': 'system', 'content': '你是测试助手'},
                    {'role': 'user', 'content': '回复"测试成功"'}
                ],
                stream=False
            )
            
            content = self._extract_content_from_response(test_response)
            if content and "测试成功" in content:
                print("✅ GLM API连接测试成功")
                return True
            else:
                print(f"⚠️  GLM API连接测试异常: 响应内容异常")
                return False
                
        except Exception as e:
            print(f"❌ GLM API连接测试失败: {str(e)}")
            return False