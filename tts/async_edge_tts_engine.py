# tts/async_edge_tts_engine.py（可选扩展）
"""edge-tts异步双队列优化实现"""
import asyncio
import threading
import queue
import tempfile
import time
import os
from typing import Optional, Dict, Set
from .edge_tts_engine import EdgeTTSClient


class AsyncEdgeTTSClient(EdgeTTSClient):
    """edge-tts异步双队列优化版"""
    
    def __init__(self, prebuffer_count: int = 2, max_queue_size: int = 50, **kwargs):
        """
        初始化异步edge-tts客户端
        
        Args:
            prebuffer_count: 预缓冲音频数量
            max_queue_size: 队列最大大小
            **kwargs: 父类参数
        """
        super().__init__(**kwargs)
        
        # 双队列系统
        self.text_queue = queue.Queue(maxsize=max_queue_size)
        self.audio_queue = queue.Queue(maxsize=max_queue_size)
        
        # 线程控制
        self.conversion_thread: Optional[threading.Thread] = None
        self.playback_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        
        # 缓存和状态
        self.audio_cache: Dict[str, str] = {}
        self.active_temp_files: Set[str] = set()
        self.prebuffer_count = prebuffer_count
        
        # 覆盖父类属性
        self.name = "AsyncEdgeTTSClient"
        
        # 启动流水线
        self._start_pipeline()
    
    def _start_pipeline(self):
        """启动转换和播放流水线线程"""
        self.stop_event.clear()
        
        # 启动转换线程
        self.conversion_thread = threading.Thread(
            target=self._conversion_worker,
            name="TTS-Conversion",
            daemon=True
        )
        
        # 启动播放线程
        self.playback_thread = threading.Thread(
            target=self._playback_worker,
            name="TTS-Playback",
            daemon=True
        )
        
        self.conversion_thread.start()
        self.playback_thread.start()
        
        print(f"✅ 双队列TTS流水线已启动 | 预缓冲: {self.prebuffer_count}")
    
    def _conversion_worker(self):
        """转换工作线程"""
        print("🔧 TTS转换线程启动")
        
        while not self.stop_event.is_set():
            try:
                text = self.text_queue.get(timeout=0.5)
                if text is None:
                    self.text_queue.task_done()
                    break
                
                # 转换文本为语音
                audio_file = self._convert_text_to_speech(text)
                
                # 放入播放队列
                self.audio_queue.put(audio_file)
                self.text_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 转换线程错误: {e}")
    
    def _convert_text_to_speech(self, text: str) -> str:
        """同步方法：将文本转换为语音文件"""
        display_text = text[:30] + "..." if len(text) > 30 else text
        print(f"[转换中] {display_text}")
        
        # 创建临时文件
        temp_fd, temp_path = tempfile.mkstemp(suffix='.mp3')
        os.close(temp_fd)
        self.active_temp_files.add(temp_path)
        
        try:
            # 异步转换
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            communicate = self.edge_tts.Communicate(
                text=text, 
                voice=self.voice,
                rate=self.rate,
                volume=self.volume
            )
            
            loop.run_until_complete(communicate.save(temp_path))
            loop.close()
            
            return temp_path
            
        except Exception as e:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            self.active_temp_files.discard(temp_path)
            raise Exception(f"TTS转换失败: {e}")
    
    def _playback_worker(self):
        """播放工作线程"""
        print("🎵 TTS播放线程启动")
        
        # 预缓冲
        print(f"等待预缓冲 ({self.prebuffer_count}个音频)...")
        start_wait = time.time()
        while (self.audio_queue.qsize() < self.prebuffer_count and 
               not self.stop_event.is_set() and
               time.time() - start_wait < 10.0):
            time.sleep(0.1)
        
        print("✅ 预缓冲完成，开始播放")
        
        while not self.stop_event.is_set():
            try:
                audio_file = self.audio_queue.get(timeout=0.5)
                if audio_file is None:
                    self.audio_queue.task_done()
                    break
                
                # 播放音频
                self._play_audio_file(audio_file)
                
                # 清理临时文件
                if audio_file in self.active_temp_files:
                    try:
                        os.unlink(audio_file)
                    except:
                        pass
                    self.active_temp_files.discard(audio_file)
                
                self.audio_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 播放线程错误: {e}")
    
    def speak(self, text: str) -> bool:
        """异步播放：将文本放入队列，立即返回"""
        try:
            self.text_queue.put_nowait(text)
            print(f"[排队] {text[:30]}... (队列: {self.text_queue.qsize()})")
            return True
        except queue.Full:
            print(f"❌ 文本队列已满，丢弃: {text[:30]}...")
            return False
    
    def wait_until_finished(self, timeout: float = 30.0) -> bool:
        """等待所有排队任务完成"""
        start_time = time.time()
        
        while (self.text_queue.unfinished_tasks > 0 or 
               self.audio_queue.unfinished_tasks > 0):
            if time.time() - start_time > timeout:
                return False
            time.sleep(0.5)
        
        return True
    
    def cleanup(self):
        """清理资源"""
        print("清理双队列TTS资源...")
        self.stop_event.set()
        
        # 发送停止信号
        try:
            self.text_queue.put_nowait(None)
            self.audio_queue.put_nowait(None)
        except:
            pass
        
        # 等待线程
        if self.conversion_thread:
            self.conversion_thread.join(timeout=2)
        if self.playback_thread:
            self.playback_thread.join(timeout=2)
        
        # 清理临时文件
        for temp_file in list(self.active_temp_files):
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
            except:
                pass
        
        self.active_temp_files.clear()
        super().cleanup()
    
    def get_queue_status(self) -> Dict:
        """获取队列状态"""
        return {
            'text_queue': self.text_queue.qsize(),
            'audio_queue': self.audio_queue.qsize(),
            'text_unfinished': self.text_queue.unfinished_tasks,
            'audio_unfinished': self.audio_queue.unfinished_tasks,
            'temp_files': len(self.active_temp_files)
        }