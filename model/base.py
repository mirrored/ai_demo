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
                
            full_response = ""
            buffer = ""
            self.sentence_manager.clear()  # 清空之前的句子
            
            for chunk in response:
                try:
                    delta = self._extract_content_from_chunk(chunk)
                    if delta is None:
                        continue
                    
                    print(delta, end='', flush=True)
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
    
    def get_sentences(self) -> List[str]:
        """获取所有收集到的句子"""
        try:
            return self.sentence_manager.get_all()
        except Exception as e:
            error_msg = f"获取句子列表失败: {str(e)}"
            self._handle_error(error_msg, e)
            return []
    
    def print_sentences(self):
        """打印所有收集到的句子"""
        try:
            sentences = self.get_sentences()
            if not sentences:
                print("没有收集到句子")
                return
                
            print("\n\n==== 收集到的句子 ====")
            for i, s in enumerate(sentences, 1):
                print(f"{i}. {s}")
        except Exception as e:
            error_msg = f"打印句子失败: {str(e)}"
            self._handle_error(error_msg, e)