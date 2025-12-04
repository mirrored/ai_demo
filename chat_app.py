"""
改进的聊天应用示例
"""

import threading
import sys
import os
import time
from model.factory import ModelFactory

# 获取当前文件的目录和父目录
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# 添加到Python路径
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

class ChatApp:
    """聊天应用"""
    
    def __init__(self):
        self.model = ModelFactory.create_model(
            model_type='glm',
            system_prompt='你是一个智能聊天助手'
        )
        self.chat_history = []
        self.is_streaming = True  # 是否使用流式输出
        self.current_response = ""  # 当前响应的完整内容
        
    def run(self):
        """运行聊天应用"""
        print("=== AI聊天助手 ===")
        print("输入你的消息，'q'退出，'clear'清空历史，'stream'切换流式模式")
        print(f"当前模式: {'流式输出' if self.is_streaming else '非流式输出'}")
        print("-" * 40)
        
        while True:
            try:
                # 用户输入
                user_input = input("\n> ").strip()
                
                if user_input.lower() == 'q':
                    print("再见！")
                    break
                elif user_input.lower() == 'clear':
                    self.chat_history.clear()
                    print("对话历史已清空")
                    continue
                elif user_input.lower() == 'stream':
                    self.is_streaming = not self.is_streaming
                    mode = '流式输出' if self.is_streaming else '非流式输出'
                    print(f"已切换到{mode}模式")
                    continue
                elif not user_input:
                    continue
                
                # 添加到历史
                self.chat_history.append(f"用户: {user_input}")
                
                # 处理用户输入
                self._process_user_input(user_input)
                
            except KeyboardInterrupt:
                print("\n\n对话被中断")
                break
            except Exception as e:
                print(f"错误: {e}")
    
    def _process_user_input(self, user_input: str):
        """处理用户输入并获取AI响应"""
        # 重置当前响应
        self.current_response = ""
        
        # 准备消息
        messages = [
            {'role': 'system', 'content': self.model.system_prompt},
            {'role': 'user', 'content': user_input}
        ]
        
        # 清空句子管理器
        self.model.sentence_manager.clear()
        
        if self.is_streaming:
            # 流式输出模式
            self._streaming_mode(messages, user_input)
        else:
            # 非流式输出模式
            self._non_streaming_mode(messages, user_input)
    
    def _streaming_mode(self, messages: list, user_input: str):
        """流式输出模式"""
        print("\n助手: ", end='', flush=True)
        
        # 使用事件来同步
        response_complete = threading.Event()
        
        def get_streaming_response():
            """获取流式响应"""
            try:
                response = self.model.ask(messages[1]['content'], stream=True)
                self.current_response = response
                
                # 添加到历史
                if self.current_response:
                    self.chat_history.append(f"助手: {self.current_response}")
                
            except Exception as e:
                print(f"\n请求错误: {e}")
            finally:
                response_complete.set()
        
        # 启动响应线程
        response_thread = threading.Thread(target=get_streaming_response, daemon=True)
        response_thread.start()
        
        # 等待响应完成（带超时）
        response_complete.wait(timeout=60)
        
        if not response_complete.is_set():
            print("\n\n⚠️ 请求超时")
        
        # 确保线程结束
        if response_thread.is_alive():
            print("正在终止超时请求...")
        
        # 换行
        print()
    
    def _non_streaming_mode(self, messages: list, user_input: str):
        """非流式输出模式"""
        print("\n助手: ", end='', flush=True)
        
        def get_non_streaming_response():
            """获取非流式响应"""
            try:
                response = self.model.ask(messages[1]['content'], stream=False)
                self.current_response = response
                
                # 直接打印完整响应
                if response:
                    print(response)
                    self.chat_history.append(f"助手: {response}")
                else:
                    print("（无响应）")
                    
            except Exception as e:
                print(f"\n请求错误: {e}")
        
        # 启动响应线程
        response_thread = threading.Thread(target=get_non_streaming_response, daemon=True)
        response_thread.start()
        
        # 等待响应完成（带超时）
        response_thread.join(timeout=60)
        
        if response_thread.is_alive():
            print("\n\n⚠️ 请求超时")
            print("正在终止超时请求...")
        
        # 换行
        print()
    
    def show_history(self):
        """显示对话历史"""
        if not self.chat_history:
            print("对话历史为空")
            return
        
        print("\n=== 对话历史 ===")
        for i, msg in enumerate(self.chat_history, 1):
            print(f"{i}. {msg}")
        print("=" * 20)


# 更简单的版本，直接使用流式输出
class SimpleChat:
    """简单聊天应用（更直接的方法）"""
    
    def __init__(self):
        self.model = ModelFactory.create_model(
            model_type='glm',
            system_prompt='你是一个智能聊天助手'
        )
        self.history = []
    
    def run(self):
        """运行简单聊天"""
        print("=== 简单AI聊天 ===")
        print("输入消息开始聊天，'q'退出，'h'查看历史，'clear'清空历史")
        print("-" * 40)
        
        while True:
            try:
                user_input = input("\n你: ").strip()
                
                if user_input.lower() == 'q':
                    print("再见！")
                    break
                elif user_input.lower() == 'h':
                    self._show_history()
                    continue
                elif user_input.lower() == 'clear':
                    self.history.clear()
                    print("历史已清空")
                    continue
                elif not user_input:
                    continue
                
                # 记录用户输入
                self.history.append(("user", user_input))
                
                # 获取AI响应
                self._get_ai_response(user_input)
                
            except KeyboardInterrupt:
                print("\n\n对话结束")
                break
            except Exception as e:
                print(f"错误: {e}")
    
    def _get_ai_response(self, user_input: str):
        """获取AI响应"""
        print("助手: ", end='', flush=True)
        
        # 使用流式输出
        try:
            response = self.model.ask(user_input, stream=True)
            
            if response:
                self.history.append(("assistant", response))
                print()  # 换行
            else:
                print("（无响应）")
                
        except Exception as e:
            print(f"错误: {e}")
    
    def _show_history(self):
        """显示对话历史"""
        if not self.history:
            print("对话历史为空")
            return
        
        print("\n--- 对话历史 ---")
        for role, content in self.history:
            prefix = "你: " if role == "user" else "AI: "
            print(f"{prefix}{content[:100]}{'...' if len(content) > 100 else ''}")
        print("--- 结束 ---")


# 调试版本：显示更多信息
class DebugChat:
    """调试版聊天应用"""
    
    def __init__(self):
        self.model = ModelFactory.create_model(
            model_type='glm',
            system_prompt='你是一个智能聊天助手'
        )
    
    def run(self):
        """运行调试版聊天"""
        print("=== 调试版AI聊天 ===")
        print("输入消息开始聊天，'q'退出，'debug'显示调试信息")
        print("-" * 40)
        
        while True:
            try:
                user_input = input("\n你: ").strip()
                
                if user_input.lower() == 'q':
                    print("再见！")
                    break
                elif user_input.lower() == 'debug':
                    self._show_debug_info()
                    continue
                elif not user_input:
                    continue
                
                print("助手: ", end='', flush=True)
                
                # 记录开始时间
                start_time = time.time()
                
                # 获取响应
                response = self.model.ask(user_input, stream=True)
                
                # 记录结束时间
                end_time = time.time()
                
                if response:
                    print(f"\n\n[调试] 响应时间: {end_time - start_time:.2f}秒")
                    print(f"[调试] 响应长度: {len(response)}字符")
                    
                    # 显示收集到的句子
                    sentences = self.model.get_sentences()
                    if sentences:
                        print(f"[调试] 收集到 {len(sentences)} 个句子:")
                        for i, s in enumerate(sentences[:3], 1):  # 只显示前3个
                            print(f"  {i}. {s[:50]}{'...' if len(s) > 50 else ''}")
                        if len(sentences) > 3:
                            print(f"  ... 还有 {len(sentences) - 3} 个句子")
                else:
                    print("（无响应）")
                    print(f"[调试] 最后错误: {self.model.get_last_error()}")
                
                print()  # 空行
                
            except KeyboardInterrupt:
                print("\n\n对话结束")
                break
            except Exception as e:
                print(f"错误: {e}")
                import traceback
                traceback.print_exc()
    
    def _show_debug_info(self):
        """显示调试信息"""
        print("\n=== 调试信息 ===")
        
        # 健康检查
        healthy, message = self.model.health_check()
        print(f"模型健康状态: {'✅ 正常' if healthy else '❌ 异常'} ({message})")
        
        # 显示模型参数
        print(f"模型名称: {self.model.model_name}")
        print(f"系统提示: {self.model.system_prompt[:50]}...")
        print(f"温度参数: {self.model.temperature}")
        print(f"最大token: {self.model.max_tokens}")
        
        # 测试API连接
        print("\n测试API连接...")
        if hasattr(self.model, 'test_connection'):
            connected = self.model.test_connection()
            print(f"API连接: {'✅ 正常' if connected else '❌ 失败'}")


if __name__ == "__main__":
    print("请选择聊天模式:")
    print("1. 完整功能版 (支持历史管理)")
    print("2. 简单聊天版 (直接对话)")
    print("3. 调试版本 (显示详细信息)")
    
    choice = input("请输入选择 (1-3, 默认2): ").strip()
    
    if choice == '1':
        app = ChatApp()
        app.run()
    elif choice == '2' or choice == '':
        chat = SimpleChat()
        chat.run()
    elif choice == '3':
        debug_chat = DebugChat()
        debug_chat.run()
    else:
        print("无效选择，使用简单聊天版")
        chat = SimpleChat()
        chat.run()