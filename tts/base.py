# tts/base.py
"""TTS基类定义"""
from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional


class TTSProvider(Enum):
    """TTS引擎提供者"""
    PYTTSX3 = "pyttsx3"
    EDGE_TTS = "edge-tts"
    
    @classmethod
    def from_string(cls, value: str):
        """从字符串创建枚举"""
        value_lower = value.lower()
        if value_lower in ["pyttsx3", "ttsx3"]:
            return cls.PYTTSX3
        elif value_lower in ["edge", "edge-tts"]:
            return cls.EDGE_TTS
        else:
            raise ValueError(f"不支持的TTS提供者: {value}")


class TTSBase(ABC):
    """TTS基类，定义通用接口"""
    
    def __init__(self, **kwargs):
        """初始化基类"""
        self.name = self.__class__.__name__
        self.is_initialized = False
        
    @abstractmethod
    def speak(self, text: str) -> bool:
        """播放文本语音
        
        Args:
            text: 要播放的文本
            
        Returns:
            播放是否成功
        """
        pass
    
    @abstractmethod
    def cleanup(self):
        """清理资源"""
        pass
    
    def get_available_voices(self) -> List[str]:
        """获取可用语音列表
        
        Returns:
            可用语音列表
        """
        return []
    
    def get_engine_info(self) -> dict:
        """获取引擎信息
        
        Returns:
            包含引擎信息的字典
        """
        return {
            "name": self.name,
            "provider": self.__class__.__module__.split('.')[-1],
            "initialized": self.is_initialized,
            "supports_async": hasattr(self, '_speak_async')
        }
    
    def test_speak(self, text: str = "测试语音合成") -> bool:
        """测试语音合成功能
        
        Args:
            text: 测试文本
            
        Returns:
            测试是否成功
        """
        try:
            print(f"测试 {self.name}: {text}")
            return self.speak(text)
        except Exception as e:
            print(f"测试失败: {e}")
            return False