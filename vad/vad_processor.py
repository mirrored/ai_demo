# vad_processor.py
import numpy as np
import torch
import time
from typing import Optional, Tuple, List, Dict, Any, Union
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VADProcessor:
    """VAD处理器基类"""
    def __init__(self, sample_rate: int = 16000, device: Optional[str] = None):
        self.sample_rate = sample_rate
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.is_loaded = False
        
    def load_model(self):
        """加载VAD模型（需要子类实现）"""
        raise NotImplementedError
        
    def detect_speech(self, audio: np.ndarray, **kwargs) -> List[Dict[str, int]]:
        """检测语音活动（需要子类实现）"""
        raise NotImplementedError
        
    def extract_speech_segments(self, audio: np.ndarray, timestamps: List[Dict[str, int]]) -> np.ndarray:
        """根据时间戳提取语音片段并合并"""
        if not timestamps:
            return np.array([])
            
        speech_segments = []
        for ts in timestamps:
            start_sample = ts['start']
            end_sample = ts['end']
            segment = audio[start_sample:end_sample]
            speech_segments.append(segment)
            
        return np.concatenate(speech_segments) if speech_segments else np.array([])
        
    def get_speech_duration(self, timestamps: List[Dict[str, int]]) -> float:
        """计算总语音时长"""
        total_duration = 0
        for ts in timestamps:
            duration = ts['end'] - ts['start']
            total_duration += duration
            
        return total_duration / self.sample_rate

class SileroVADProcessor(VADProcessor):
    """使用Silero VAD模型进行语音活动检测"""
    
    def __init__(self, sample_rate: int = 16000, device: Optional[str] = None, 
                 model_type: str = "silero_vad", **kwargs):
        super().__init__(sample_rate, device)
        self.model_type = model_type
        self.kwargs = kwargs
        
    def load_model(self):
        """加载Silero VAD模型"""
        try:
            from silero_vad import load_silero_vad
            logger.info(f"正在加载Silero VAD模型，设备: {self.device}")
            
            # 设置线程数
            torch.set_num_threads(1)
            
            self.model = load_silero_vad()
            self.is_loaded = True
            logger.info("Silero VAD模型加载完成")
            
        except ImportError as e:
            raise ImportError("请安装silero_vad包: pip install silero")
        except Exception as e:
            logger.error(f"加载Silero VAD模型失败: {e}")
            raise
            
    def detect_speech(self, audio: np.ndarray, **kwargs) -> List[Dict[str, int]]:
        """
        检测语音活动
        
        Args:
            audio: 音频数据 (numpy数组)
            **kwargs: 额外的检测参数
            
        Returns:
            语音时间戳列表，每个元素包含 'start' 和 'end' 键
        """
        if not self.is_loaded or self.model is None:
            self.load_model()
            
        try:
            from silero_vad import get_speech_timestamps
            
            # 合并默认参数和传入参数
            detect_kwargs = {
                'sampling_rate': self.sample_rate,
                'threshold': 0.5,  # 默认阈值
                'min_speech_duration_ms': 250,  # 最小语音时长
                'min_silence_duration_ms': 100,  # 最小静音时长
                'speech_pad_ms': 30,  # 语音填充
                'window_size_samples': None,  # 自动计算
                'return_seconds': False,  # 返回样本索引
            }
            detect_kwargs.update(kwargs)
            
            logger.info("开始VAD检测...")
            start_time = time.time()
            
            timestamps = get_speech_timestamps(
                audio,
                self.model,
                **detect_kwargs
            )
            
            detect_time = time.time() - start_time
            logger.info(f"VAD检测完成，找到 {len(timestamps)} 段语音，"
                       f"耗时: {detect_time:.3f}秒")
            
            # 计算语音时长占比
            if len(audio) > 0:
                total_duration = len(audio) / self.sample_rate
                speech_duration = self.get_speech_duration(timestamps)
                speech_ratio = speech_duration / total_duration if total_duration > 0 else 0
                logger.info(f"语音时长: {speech_duration:.2f}s / {total_duration:.2f}s "
                          f"({speech_ratio:.1%})")
                
            return timestamps
            
        except Exception as e:
            logger.error(f"VAD检测失败: {e}")
            raise
            
    def detect_speech_with_stats(self, audio: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        检测语音并返回统计信息
        
        Returns:
            包含时间戳和统计信息的字典
        """
        timestamps = self.detect_speech(audio, **kwargs)
        speech_audio = self.extract_speech_segments(audio, timestamps)
        
        stats = {
            'timestamps': timestamps,
            'speech_audio': speech_audio,
            'num_segments': len(timestamps),
            'total_audio_duration': len(audio) / self.sample_rate if len(audio) > 0 else 0,
            'speech_duration': self.get_speech_duration(timestamps),
            'speech_ratio': 0,
        }
        
        if stats['total_audio_duration'] > 0:
            stats['speech_ratio'] = stats['speech_duration'] / stats['total_audio_duration']
            
        return stats

class WebRTCVADProcessor(VADProcessor):
    """使用WebRTC VAD进行语音活动检测（轻量级）"""
    
    def __init__(self, sample_rate: int = 16000, aggressiveness: int = 3, **kwargs):
        super().__init__(sample_rate)
        self.aggressiveness = aggressiveness  # 0-3，3最激进
        self.frame_duration_ms = 30  # 30ms帧
        self.frame_size = int(sample_rate * self.frame_duration_ms / 1000)
        
    def load_model(self):
        """加载WebRTC VAD模型"""
        try:
            import webrtcvad
            self.model = webrtcvad.Vad(self.aggressiveness)
            self.is_loaded = True
            logger.info(f"WebRTC VAD模型加载完成，攻击性: {self.aggressiveness}")
            
        except ImportError as e:
            raise ImportError("请安装webrtcvad包: pip install webrtcvad")
            
    def detect_speech(self, audio: np.ndarray, **kwargs) -> List[Dict[str, int]]:
        """
        使用WebRTC VAD检测语音
        
        注意：WebRTC VAD需要16kHz、16位、单声道音频
        """
        if not self.is_loaded or self.model is None:
            self.load_model()
            
        # 确保音频格式正确
        if audio.dtype != np.int16:
            # 转换为int16
            audio_int16 = (audio * 32768).astype(np.int16)
        else:
            audio_int16 = audio
            
        # 确保采样率正确
        if self.sample_rate != 16000:
            logger.warning(f"WebRTC VAD需要16kHz音频，当前为{self.sample_rate}Hz")
            
        timestamps = []
        frame_size_bytes = self.frame_size * 2  # int16是2字节
        
        # 将音频分割成帧
        num_frames = len(audio_int16) // self.frame_size
        speech_start = None
        
        for i in range(num_frames):
            start_idx = i * self.frame_size
            end_idx = start_idx + self.frame_size
            
            if end_idx > len(audio_int16):
                break
                
            frame = audio_int16[start_idx:end_idx]
            frame_bytes = frame.tobytes()
            
            # 检测当前帧是否为语音
            is_speech = self.model.is_speech(frame_bytes, self.sample_rate)
            
            if is_speech and speech_start is None:
                # 语音开始
                speech_start = start_idx
            elif not is_speech and speech_start is not None:
                # 语音结束
                timestamps.append({
                    'start': speech_start,
                    'end': start_idx
                })
                speech_start = None
                
        # 处理最后一段语音
        if speech_start is not None:
            timestamps.append({
                'start': speech_start,
                'end': len(audio_int16)
            })
            
        logger.info(f"WebRTC VAD检测完成，找到 {len(timestamps)} 段语音")
        return timestamps

class SimpleEnergyVADProcessor(VADProcessor):
    """简单的基于能量的VAD检测器（无需外部依赖）"""
    
    def __init__(self, sample_rate: int = 16000, threshold: float = 0.01, 
                 frame_duration_ms: int = 30, min_speech_duration_ms: int = 250,
                 **kwargs):
        super().__init__(sample_rate)
        self.threshold = threshold
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.min_speech_frames = max(1, int(min_speech_duration_ms / frame_duration_ms))
        
    def load_model(self):
        """无需加载模型"""
        self.is_loaded = True
        logger.info("能量VAD初始化完成")
        
    def detect_speech(self, audio: np.ndarray, **kwargs) -> List[Dict[str, int]]:
        """
        基于能量检测语音活动
        
        Args:
            audio: 音频数据
            **kwargs: 可以包含自定义阈值等参数
        """
        if not self.is_loaded:
            self.load_model()
            
        # 使用传入的阈值或默认阈值
        threshold = kwargs.get('threshold', self.threshold)
        
        timestamps = []
        num_frames = len(audio) // self.frame_size
        
        # 计算每帧的能量
        energies = []
        for i in range(num_frames):
            start_idx = i * self.frame_size
            end_idx = min(start_idx + self.frame_size, len(audio))
            frame = audio[start_idx:end_idx]
            
            # 计算帧的能量（均方根）
            if len(frame) > 0:
                energy = np.sqrt(np.mean(frame ** 2))
            else:
                energy = 0
                
            energies.append(energy)
            
        # 检测语音段
        speech_start = None
        speech_frames = 0
        
        for i, energy in enumerate(energies):
            is_speech = energy > threshold
            
            if is_speech:
                speech_frames += 1
                if speech_start is None:
                    speech_start = i
            else:
                if speech_start is not None and speech_frames >= self.min_speech_frames:
                    # 找到有效的语音段
                    timestamps.append({
                        'start': speech_start * self.frame_size,
                        'end': i * self.frame_size
                    })
                    
                speech_start = None
                speech_frames = 0
                
        # 处理最后一段语音
        if speech_start is not None and speech_frames >= self.min_speech_frames:
            timestamps.append({
                'start': speech_start * self.frame_size,
                'end': len(audio)
            })
            
        logger.info(f"能量VAD检测完成，找到 {len(timestamps)} 段语音")
        return timestamps

class VADManager:
    """VAD管理器，支持多种VAD算法"""
    
    # 支持的VAD类型
    VAD_TYPES = {
        "silero": SileroVADProcessor,
        "webrtc": WebRTCVADProcessor,
        "energy": SimpleEnergyVADProcessor,
    }
    
    def __init__(self, vad_type: str = "silero", **kwargs):
        """
        初始化VAD管理器
        
        Args:
            vad_type: VAD类型，支持 "silero", "webrtc", "energy"
            **kwargs: VAD特定的参数
        """
        vad_type = vad_type.lower()
        if vad_type not in self.VAD_TYPES:
            raise ValueError(f"不支持的VAD类型: {vad_type}。"
                           f"支持的VAD类型: {list(self.VAD_TYPES.keys())}")
        
        logger.info(f"初始化VAD处理器，类型: {vad_type}")
        self.vad_type = vad_type
        self.vad_processor = self.VAD_TYPES[vad_type](**kwargs)
        logger.info(f"VAD处理器初始化完成")
        
    def detect_speech(self, audio: np.ndarray, **kwargs) -> List[Dict[str, int]]:
        """
        检测语音活动
        
        Args:
            audio: 音频数据
            **kwargs: 额外的检测参数
            
        Returns:
            语音时间戳列表
        """
        return self.vad_processor.detect_speech(audio, **kwargs)
    
    def detect_speech_with_stats(self, audio: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        检测语音并返回统计信息
        """
        return self.vad_processor.detect_speech_with_stats(audio, **kwargs)
    
    def extract_speech_segments(self, audio: np.ndarray, 
                                timestamps: List[Dict[str, int]]) -> np.ndarray:
        """提取语音片段"""
        return self.vad_processor.extract_speech_segments(audio, timestamps)
    
    def process_audio(self, audio: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        处理音频：检测语音并提取语音片段
        
        Returns:
            处理结果字典
        """
        stats = self.detect_speech_with_stats(audio, **kwargs)
        
        # 添加提取的语音片段
        if 'speech_audio' not in stats:
            stats['speech_audio'] = self.extract_speech_segments(audio, stats['timestamps'])
            
        return stats
    
    def get_processor_info(self) -> Dict[str, Any]:
        """获取处理器信息"""
        return {
            "vad_type": self.vad_type,
            "sample_rate": self.vad_processor.sample_rate,
            "device": self.vad_processor.device if hasattr(self.vad_processor, 'device') else None,
        }

# 工具函数
def create_vad_processor(vad_type: str = "silero", **kwargs) -> VADProcessor:
    """创建VAD处理器实例"""
    return VADManager(vad_type=vad_type, **kwargs).vad_processor

def get_available_vad_types() -> List[str]:
    """获取可用的VAD类型列表"""
    return list(VADManager.VAD_TYPES.keys())

def preprocess_audio_for_vad(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    为VAD预处理音频
    
    Args:
        audio: 原始音频数据
        sample_rate: 目标采样率
        
    Returns:
        预处理后的音频
    """
    # 归一化
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
        
    # 如果有必要，重采样到目标采样率
    # 这里可以使用librosa或scipy.signal.resample
    
    return audio

# 实时VAD处理器
class RealTimeVAD:
    """实时VAD处理器，用于流式音频处理"""
    
    def __init__(self, vad_processor: VADProcessor, buffer_duration: float = 1.0):
        """
        初始化实时VAD
        
        Args:
            vad_processor: VAD处理器实例
            buffer_duration: 缓冲区时长（秒）
        """
        self.vad_processor = vad_processor
        self.sample_rate = vad_processor.sample_rate
        self.buffer_duration = buffer_duration
        self.buffer_size = int(buffer_duration * self.sample_rate)
        self.audio_buffer = np.array([])
        self.speech_detected = False
        self.speech_start_time = None
        
    def process_chunk(self, audio_chunk: np.ndarray) -> Dict[str, Any]:
        """
        处理音频块
        
        Args:
            audio_chunk: 音频块数据
            
        Returns:
            处理结果
        """
        # 添加到缓冲区
        self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk]) \
            if len(self.audio_buffer) > 0 else audio_chunk
        
        # 保持缓冲区大小
        if len(self.audio_buffer) > self.buffer_size:
            self.audio_buffer = self.audio_buffer[-self.buffer_size:]
            
        # 在缓冲区上运行VAD
        result = {
            'has_speech': False,
            'speech_duration': 0,
            'buffer_size': len(self.audio_buffer)
        }
        
        if len(self.audio_buffer) >= self.sample_rate * 0.5:  # 至少0.5秒
            timestamps = self.vad_processor.detect_speech(self.audio_buffer)
            
            if timestamps:
                result['has_speech'] = True
                result['speech_duration'] = self.vad_processor.get_speech_duration(timestamps)
                
        return result
        
    def reset(self):
        """重置缓冲区"""
        self.audio_buffer = np.array([])
        self.speech_detected = False
        self.speech_start_time = None

if __name__ == "__main__":
    # 示例使用
    print("可用的VAD类型:", get_available_vad_types())
    
    # 创建Silero VAD处理器
    vad = VADManager(vad_type="silero", sample_rate=16000)
    print("VAD处理器信息:", vad.get_processor_info())
    
    # 创建能量VAD处理器（轻量级）
    energy_vad = create_vad_processor("energy", threshold=0.02)