# base_model.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from sentence.sentence_manager import SentenceManager
from sentence.sentence_tokenizer import split_stream_text
import traceback


class BaseLLM(ABC):
    """大语言模型基类"""
    
    def __init__(self, 
                 model_name: str = None,
                 system_prompt: str = "你是一个有用的助手",
                 temperature: float = 0.7,
                 max_tokens: int = 100000):
        """
        初始化大模型
        
        Args:
            model_name: 模型名称
            system_prompt: 系统提示词
            temperature: 温度参数
            max_tokens: 最大token数
        """
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.sentence_manager = SentenceManager()
        self.client = None
        self.last_error = None  # 记录最后一次错误信息
        
    @abstractmethod
    def _initialize_client(self):
        """初始化客户端"""
        pass
    
    @abstractmethod
    def _create_completion(self, messages: List[Dict], stream: bool = True) -> Any:
        """创建补全请求"""
        pass
    
    def set_system_prompt(self, prompt: str):
        """设置系统提示词"""
        self.system_prompt = prompt
    
    def set_parameters(self, temperature: float = None, max_tokens: int = None):
        """设置模型参数"""
        if temperature is not None:
            self.temperature = temperature
        if max_tokens is not None:
            self.max_tokens = max_tokens
    
    def ask(self, question: str, stream: bool = True) -> str:
        """
        提问并获取回答
        
        Args:
            question: 用户问题
            stream: 是否使用流式输出
            
        Returns:
            完整回答文本，如果出错返回空字符串
        """
        try:
            messages = [
                {'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': question}
            ]
            
            if stream:
                return self._ask_stream(messages)
            else:
                return self._ask_non_stream(messages)
                
        except Exception as e:
            error_msg = f"提问过程中发生错误: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    def _ask_stream(self, messages: List[Dict]) -> str:
        """流式提问"""
        try:
            response = self._create_completion(messages, stream=True)
            if response is None:
                raise ValueError("API返回空响应")
            
            # 检查response是否真的是可迭代的响应对象
            # 有些API在出错时可能返回错误对象而不是响应流
            if hasattr(response, 'error'):
                error_msg = getattr(response, 'error', {}).get('message', '未知错误')
                raise Exception(f"API返回错误: {error_msg}")
            
            full_response = ""
            buffer = ""
            self.sentence_manager.clear()  # 清空之前的句子
            
            try:
                for chunk in response:
                    try:
                        delta = self._extract_content_from_chunk(chunk)
                        if delta is None:
                            continue
                        
                        # 不再直接打印，而是存储到缓冲区
                        full_response += delta
                        buffer += delta
                        
                        # 分离出完整句子
                        complete_sentences, buffer = split_stream_text(buffer)
                        
                        # 存入句子管理器
                        for sentence in complete_sentences:
                            self.sentence_manager.add(sentence)
                            
                    except Exception as e:
                        error_msg = f"处理流式数据块时出错: {str(e)}"
                        self._handle_error(error_msg, e)
                        # 继续处理下一个chunk，而不是中断整个流
                        
            except (TypeError, StopIteration) as e:
                # 处理可迭代错误
                if isinstance(e, TypeError) and "not iterable" in str(e):
                    # response不可迭代，可能是错误响应
                    error_msg = f"API响应不可迭代，可能是错误响应: {str(e)}"
                else:
                    error_msg = f"迭代响应时出错: {str(e)}"
                raise Exception(error_msg) from e
            except Exception as e:
                # 其他迭代错误
                error_msg = f"处理响应流时出错: {str(e)}"
                raise Exception(error_msg) from e
            
            # 处理缓冲区剩余内容
            if buffer.strip():
                self.sentence_manager.add(buffer.strip())
            
            return full_response
            
        except Exception as e:
            error_msg = f"流式请求失败: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    def _ask_non_stream(self, messages: List[Dict]) -> str:
        """非流式提问"""
        try:
            response = self._create_completion(messages, stream=False)
            if response is None:
                raise ValueError("API返回空响应")
                
            content = self._extract_content_from_response(response)
            
            # 添加到句子管理器
            self.sentence_manager.clear()
            if content:
                self.sentence_manager.add(content)
            
            return content or ""
            
        except Exception as e:
            error_msg = f"非流式请求失败: {str(e)}"
            self._handle_error(error_msg, e)
            return ""
    
    @abstractmethod
    def _extract_content_from_chunk(self, chunk: Any) -> str:
        """从chunk中提取内容"""
        pass
    
    @abstractmethod
    def _extract_content_from_response(self, response: Any) -> str:
        """从响应中提取内容"""
        pass
    
    def get_next_sentence(self, timeout: float = None) -> Optional[str]:
        """
        获取下一个待处理的句子（阻塞版本）
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            如果有未处理的句子，返回句子内容，否则返回None
        """
        try:
            return self.sentence_manager.get_next_sentence(timeout)
        except Exception as e:
            error_msg = f"获取下一个句子失败: {str(e)}"
            self._handle_error(error_msg, e)
            return None
    
    def get_next_sentence_in_order(self) -> Optional[str]:
        """
        按顺序获取下一个句子（非阻塞版本）
        
        Returns:
            如果有未处理的句子，返回句子内容，否则返回None
        """
        try:
            return self.sentence_manager.get_next_in_order()
        except Exception as e:
            error_msg = f"获取下一个句子失败: {str(e)}"
            self._handle_error(error_msg, e)
            return None
    
    def has_more_sentences(self) -> bool:
        """
        检查是否还有未处理的句子
        
        Returns:
            如果还有未处理的句子返回True，否则返回False
        """
        try:
            return self.sentence_manager.has_more_sentences()
        except Exception as e:
            error_msg = f"检查句子状态失败: {str(e)}"
            self._handle_error(error_msg, e)
            return False
    
    def get_all_sentences(self) -> List[str]:
        """获取所有收集到的句子"""
        try:
            return self.sentence_manager.get_all()
        except Exception as e:
            error_msg = f"获取句子列表失败: {str(e)}"
            self._handle_error(error_msg, e)
            return []
    
    def reset_sentence_manager(self):
        """重置句子管理器"""
        try:
            self.sentence_manager.clear()
        except Exception as e:
            error_msg = f"重置句子管理器失败: {str(e)}"
            self._handle_error(error_msg, e)
    
    def _handle_error(self, error_msg: str, exception: Exception = None):
        """
        统一处理错误
        
        Args:
            error_msg: 错误信息
            exception: 异常对象
        """
        self.last_error = error_msg
        
        # 打印错误信息
        print(f"\n❌ 错误: {error_msg}")
        
        # 如果需要更详细的错误信息
        if exception:
            print(f"   异常类型: {type(exception).__name__}")
            
        # 打印堆栈跟踪（调试时使用）
        # print("堆栈跟踪:")
        # traceback.print_exc()
    
    def get_last_error(self) -> Optional[str]:
        """获取最后一次错误信息"""
        return self.last_error
    
    def clear_error(self):
        """清除错误记录"""
        self.last_error = None
    
    def health_check(self) -> Tuple[bool, str]:
        """
        健康检查
        
        Returns:
            (是否健康, 状态信息)
        """
        try:
            # 简单的健康检查：发送一个测试请求
            test_response = self.ask("你好", stream=False)
            if test_response:
                return True, "模型响应正常"
            else:
                return False, "模型无响应"
        except Exception as e:
            return False, f"健康检查失败: {str(e)}"
    
    def safe_ask(self, question: str, max_retries: int = 3, stream: bool = True) -> str:
        """
        安全的提问方法，支持重试
        
        Args:
            question: 用户问题
            max_retries: 最大重试次数
            stream: 是否使用流式输出
            
        Returns:
            回答文本，如果所有重试都失败返回空字符串
        """
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    print(f"\n🔄 第 {attempt + 1} 次重试...")
                
                response = self.ask(question, stream=stream)
                
                if response:  # 如果有有效响应
                    return response
                elif attempt == max_retries - 1:  # 最后一次尝试也失败了
                    print(f"\n⚠️  请求失败，已重试 {max_retries} 次")
                    return ""
                else:
                    print(f"⚠️  请求无响应，将在 {attempt + 1} 秒后重试...")
                    import time
                    time.sleep(attempt + 1)  # 指数退避
                    
            except Exception as e:
                if attempt == max_retries - 1:
                    error_msg = f"所有重试都失败: {str(e)}"
                    self._handle_error(error_msg, e)
                    return ""
                else:
                    print(f"⚠️  第 {attempt + 1} 次尝试失败: {str(e)}")
                    import time
                    time.sleep(attempt + 1)  # 指数退避
        
        return ""
    
    def print_sentences(self):
        """打印所有收集到的句子"""
        try:
            sentences = self.get_all_sentences()
            if not sentences:
                print("没有收集到句子")
                return
                
            print("\n\n==== 收集到的句子 ====")
            for i, s in enumerate(sentences, 1):
                print(f"{i}. {s}")
        except Exception as e:
            error_msg = f"打印句子失败: {str(e)}"
            self._handle_error(error_msg, e)