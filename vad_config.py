# vad_config.py
"""
VAD配置示例
"""

VAD_CONFIGS = {
    "default": {
        "vad_type": "silero",
        "sample_rate": 16000,
        "threshold": 0.5,
        "min_speech_duration_ms": 250,
        "min_silence_duration_ms": 100,
    },
    
    "sensitive": {
        "vad_type": "silero",
        "sample_rate": 16000,
        "threshold": 0.3,  # 更敏感
        "min_speech_duration_ms": 150,  # 更短的语音段
        "min_silence_duration_ms": 50,  # 更短的静音
    },
    
    "conservative": {
        "vad_type": "silero",
        "sample_rate": 16000,
        "threshold": 0.7,  # 更保守
        "min_speech_duration_ms": 500,  # 更长的语音段
        "min_silence_duration_ms": 200,  # 更长的静音
    },
    
    "lightweight": {
        "vad_type": "energy",  # 轻量级
        "sample_rate": 16000,
        "threshold": 0.02,
        "frame_duration_ms": 30,
        "min_speech_duration_ms": 250,
    },
    
    "realtime": {
        "vad_type": "webrtc",
        "sample_rate": 16000,
        "aggressiveness": 3,  # 最激进
    },
}

def get_vad_config(config_name: str = "default") -> dict:
    """获取VAD配置"""
    return VAD_CONFIGS.get(config_name, VAD_CONFIGS["default"])