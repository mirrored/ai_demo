# tts/pyttsx3_engine.py
"""pyttsx3 TTS引擎实现"""
import time
from typing import List, Optional
from .base import TTSBase


class PyTTSX3Engine(TTSBase):
    """pyttsx3引擎实现"""
    
    def __init__(self, rate: int = 150, volume: float = 1.0, voice: Optional[str] = None):
        """
        初始化pyttsx3引擎
        
        Args:
            rate: 语速 (默认150)
            volume: 音量 (0.0-1.0)
            voice: 语音ID (可选)
        """
        super().__init__()
        
        try:
            import pyttsx3
            self.pyttsx3 = pyttsx3
            
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', rate)
            self.engine.setProperty('volume', volume)
            
            if voice:
                voices = self.engine.getProperty('voices')
                for v in voices:
                    if voice in v.id or voice in v.name:
                        self.engine.setProperty('voice', v.id)
                        print(f"使用语音: {v.name}")
                        break
            
            self.is_initialized = True
            print(f"✅ pyttsx3初始化成功 | 语速: {rate} | 音量: {volume}")
            
        except ImportError as e:
            raise ImportError("请安装pyttsx3: pip install pyttsx3")
        except Exception as e:
            raise Exception(f"pyttsx3初始化失败: {e}")
    
    def speak(self, text: str) -> bool:
        """播放文本语音"""
        if not self.is_initialized:
            print("❌ pyttsx3未初始化")
            return False
        
        try:
            start_time = time.time()
            self.engine.say(text)
            self.engine.runAndWait()
            duration = time.time() - start_time
            
            # 计算语速
            char_count = len(text)
            speed = char_count / duration if duration > 0 else 0
            print(f"  播放完成 | 时长: {duration:.2f}s | 语速: {speed:.0f}字/秒")
            
            return True
        except Exception as e:
            print(f"❌ pyttsx3播放失败: {e}")
            return False
    
    def cleanup(self):
        """清理资源"""
        try:
            if hasattr(self, 'engine') and self.engine:
                self.engine.stop()
                del self.engine
                print("✅ pyttsx3资源已清理")
        except Exception as e:
            print(f"清理pyttsx3资源时出错: {e}")
    
    def get_available_voices(self) -> List[str]:
        """获取可用语音列表"""
        try:
            voices = self.engine.getProperty('voices')
            return [f"{v.name} ({v.id})" for v in voices]
        except:
            return []
    
    def set_rate(self, rate: int):
        """设置语速"""
        if hasattr(self, 'engine'):
            self.engine.setProperty('rate', rate)
    
    def set_volume(self, volume: float):
        """设置音量"""
        if hasattr(self, 'engine'):
            self.engine.setProperty('volume', volume)
    
    def get_engine_info(self) -> dict:
        """获取引擎信息"""
        info = super().get_engine_info()
        info.update({
            "type": "pyttsx3",
            "description": "本地TTS引擎，无需网络",
            "requires_network": False
        })
        return info