# tts/manager.py
"""TTS管理器，管理后台播放线程"""
import queue
import threading
import time
from typing import Optional, Union, Dict, Any
from .base import TTSBase, TTSProvider
from .pyttsx3_engine import PyTTSX3Engine
from .edge_tts_engine import EdgeTTSClient


class TTSManager:
    """TTS管理器，管理后台播放线程"""
    
    def __init__(self, 
                 provider: Union[TTSProvider, str] = TTSProvider.PYTTSX3,
                 **engine_kwargs):
        """
        初始化TTS管理器
        
        Args:
            provider: TTS提供者 (PYTTSX3 或 EDGE_TTS) 或字符串
            **engine_kwargs: 传递给TTS引擎的参数
        """
        self.tts_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.is_paused = False
        self.pause_event = threading.Event()
        self.pause_event.set()  # 初始状态为不暂停
        
        # 处理provider参数
        if isinstance(provider, str):
            self.provider = TTSProvider.from_string(provider)
        else:
            self.provider = provider
            
        self.engine_kwargs = engine_kwargs
        
        # 根据provider创建TTS引擎实例
        self.tts_engine = self._create_tts_engine()
        
        # 启动工作线程
        self.worker_thread = threading.Thread(
            target=self._tts_worker, 
            name="TTS-Worker",
            daemon=True
        )
        self.worker_thread.start()
        
        print(f"✅ TTS管理器已初始化 | 引擎: {self.provider.value} | 线程: {self.worker_thread.name}")
    
    def _create_tts_engine(self) -> TTSBase:
        """创建TTS引擎实例"""
        try:
            if self.provider == TTSProvider.PYTTSX3:
                return PyTTSX3Engine(**self.engine_kwargs)
            elif self.provider == TTSProvider.EDGE_TTS:
                return EdgeTTSClient(**self.engine_kwargs)
            else:
                raise ValueError(f"不支持的TTS提供者: {self.provider}")
        except Exception as e:
            print(f"创建TTS引擎失败: {e}")
            print("尝试使用备用引擎...")
            
            # 如果edge-tts失败，尝试回退到pyttsx3
            if self.provider == TTSProvider.EDGE_TTS:
                print("回退到pyttsx3引擎...")
                try:
                    # 移除edge-tts特定参数
                    safe_kwargs = {k: v for k, v in self.engine_kwargs.items() 
                                  if k in ['rate', 'volume', 'voice']}
                    return PyTTSX3Engine(**safe_kwargs)
                except Exception as e2:
                    print(f"回退引擎也失败: {e2}")
            
            raise
    
    def _tts_worker(self):
        """TTS工作线程"""
        print(f"🎵 TTS工作线程启动 (线程: {threading.current_thread().name})")
        
        while not self.stop_event.is_set():
            try:
                # 检查暂停状态
                self.pause_event.wait()
                
                # 从队列获取文本
                try:
                    text = self.tts_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                
                if text is None:
                    # 终止信号
                    self.tts_queue.task_done()
                    break
                
                # 缩短显示文本
                display_text = text[:50] + "..." if len(text) > 50 else text
                print(f"\n[TTS排队] {display_text} (队列长度: {self.tts_queue.qsize()})")
                
                # 使用TTS引擎播放
                start_time = time.time()
                
                success = self.tts_engine.speak(text)
                
                if success:
                    end_time = time.time()
                    duration = end_time - start_time
                    print(f"[TTS完成] 耗时: {duration:.2f}s | 速度: {len(text)/duration:.0f}字/秒")
                else:
                    print("[TTS失败] 播放出错")
                
                self.tts_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ TTS播放出错: {e}")
                if not self.tts_queue.empty():
                    self.tts_queue.task_done()
        
        print(f"🎵 TTS工作线程退出 (线程: {threading.current_thread().name})")
    
    def speak(self, text: str, priority: bool = False):
        """添加文本到播放队列
        
        Args:
            text: 要播放的文本
            priority: 是否优先播放（插入队列前面）
        """
        if priority and hasattr(self.tts_queue, '_qsize'):
            # 注意：queue.Queue没有官方的方法插入到前面
            # 这里我们使用一个简单的方法：清空并重新添加
            # 实际应用中可能需要更复杂的优先级队列
            items = []
            while not self.tts_queue.empty():
                try:
                    item = self.tts_queue.get_nowait()
                    if item is not None:
                        items.append(item)
                    self.tts_queue.task_done()
                except queue.Empty:
                    break
            
            # 先添加新文本，再加回原有文本
            self.tts_queue.put(text)
            for item in items:
                self.tts_queue.put(item)
        else:
            self.tts_queue.put(text)
    
    def pause(self):
        """暂停TTS播放"""
        if not self.is_paused:
            self.is_paused = True
            self.pause_event.clear()
            print("⏸️ TTS已暂停")
    
    def resume(self):
        """恢复TTS播放"""
        if self.is_paused:
            self.is_paused = False
            self.pause_event.set()
            print("▶️ TTS已恢复")
    
    def clear_queue(self):
        """清空播放队列"""
        with self.tts_queue.mutex:
            self.tts_queue.queue.clear()
        print("🗑️ TTS队列已清空")
    
    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """等待所有TTS任务完成
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            是否在超时前完成
        """
        try:
            if timeout:
                # 实现带超时的等待
                start_time = time.time()
                while self.tts_queue.unfinished_tasks > 0:
                    if time.time() - start_time > timeout:
                        print(f"⏰ 等待TTS超时 ({timeout}s)")
                        return False
                    time.sleep(0.1)
                return True
            else:
                self.tts_queue.join()
                return True
        except Exception as e:
            print(f"等待TTS任务时出错: {e}")
            return False
    
    def stop(self, wait: bool = True, timeout: float = 2.0):
        """停止TTS管理器
        
        Args:
            wait: 是否等待当前任务完成
            timeout: 等待超时时间（秒）
        """
        print("🛑 正在停止TTS管理器...")
        
        # 恢复播放以确保能处理完队列
        self.resume()
        
        if wait:
            # 等待队列完成（带超时）
            success = self.wait_all(timeout)
            if not success:
                print("⚠️  部分TTS任务未完成")
        
        # 设置停止事件
        self.stop_event.set()
        
        # 发送终止信号到队列
        try:
            self.tts_queue.put_nowait(None)
        except queue.Full:
            pass
        
        # 等待线程结束
        self.worker_thread.join(timeout=2.0)
        
        # 清理引擎资源
        if hasattr(self, 'tts_engine'):
            self.tts_engine.cleanup()
        
        print("✅ TTS管理器已停止")
    
    def get_queue_status(self) -> Dict[str, Any]:
        """获取队列状态信息"""
        return {
            'queue_size': self.tts_queue.qsize(),
            'unfinished_tasks': self.tts_queue.unfinished_tasks,
            'is_paused': self.is_paused,
            'worker_alive': self.worker_thread.is_alive(),
            'engine_info': self.tts_engine.get_engine_info()
        }
    
    def print_status(self):
        """打印TTS管理器状态"""
        status = self.get_queue_status()
        print("\n📊 TTS管理器状态:")
        print(f"  队列长度: {status['queue_size']}")
        print(f"  待完成任务: {status['unfinished_tasks']}")
        print(f"  暂停状态: {status['is_paused']}")
        print(f"  工作线程: {'运行中' if status['worker_alive'] else '已停止'}")
        print(f"  引擎信息: {status['engine_info']}")