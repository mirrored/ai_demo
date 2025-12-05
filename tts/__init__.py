# tts/__init__.py
"""TTS模块包"""

from .base import TTSBase, TTSProvider
from .manager import TTSManager
from .pyttsx3_engine import PyTTSX3Engine
from .edge_tts_engine import EdgeTTSClient
from .async_edge_tts_engine import AsyncEdgeTTSClient

__all__ = [
    'TTSBase',
    'TTSProvider', 
    'TTSManager',
    'PyTTSX3Engine',
    'EdgeTTSClient',
    'AsyncEdgeTTSClient',
    'initialize_tts_manager'  # 向后兼容的快捷函数
]

# 向后兼容的快捷函数
def initialize_tts_manager(provider="pyttsx3", engine_kwargs=None):
    """初始化TTS管理器（兼容旧代码）"""
    from .manager import TTSManager
    from .base import TTSProvider
    
    if engine_kwargs is None:
        engine_kwargs = {}
    
    if isinstance(provider, str):
        provider = TTSProvider(provider.lower())
    
    return TTSManager(provider=provider, **engine_kwargs)