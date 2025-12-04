# audio_input.py
import numpy as np
import pyaudio
import wave
import time
import threading
import queue
from typing import Optional, Union, List, Callable, Dict, Any
import logging
import os

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioInputBase:
    """音频输入基类"""
    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 0.1):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_size = int(sample_rate * chunk_duration)
        self.is_running = False
        self.callback = None
        
    def start(self, callback: Optional[Callable] = None):
        """开始音频输入"""
        raise NotImplementedError
        
    def stop(self):
        """停止音频输入"""
        raise NotImplementedError
        
    def get_audio_data(self) -> np.ndarray:
        """获取音频数据（阻塞方式）"""
        raise NotImplementedError

class PCMFileInput(AudioInputBase):
    """PCM文件输入"""
    
    def __init__(self, file_path: str, sample_rate: int = 16000, chunk_duration: float = 0.1):
        super().__init__(sample_rate, chunk_duration)
        self.file_path = file_path
        self.audio_data = None
        self.current_position = 0
        
    def load_audio_data(self) -> np.ndarray:
        """加载PCM文件数据"""
        logger.info(f"正在加载PCM文件: {self.file_path}")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"PCM文件不存在: {self.file_path}")
            
        with open(self.file_path, 'rb') as f:
            raw_pcm_data = f.read()
            
        # 转换为numpy数组
        pcm_array = np.frombuffer(raw_pcm_data, dtype=np.int16)
        wav_data = pcm_array.astype(np.float32) / 32768.0
        
        logger.info(f"PCM文件加载完成，长度: {len(wav_data)} 采样点，"
                   f"时长: {len(wav_data)/self.sample_rate:.2f}秒")
        
        return wav_data
    
    def start(self, callback: Optional[Callable] = None):
        """开始播放PCM文件"""
        if self.audio_data is None:
            self.audio_data = self.load_audio_data()
            
        self.is_running = True
        self.callback = callback
        
        if callback:
            # 创建一个线程来模拟实时音频输入
            thread = threading.Thread(target=self._simulate_stream)
            thread.daemon = True
            thread.start()
            
    def _simulate_stream(self):
        """模拟实时音频流"""
        total_samples = len(self.audio_data)
        chunk_samples = int(self.sample_rate * self.chunk_duration)
        
        for start in range(0, total_samples, chunk_samples):
            if not self.is_running:
                break
                
            end = min(start + chunk_samples, total_samples)
            chunk = self.audio_data[start:end]
            
            if len(chunk) > 0 and self.callback:
                self.callback(chunk)
                
            # 模拟实时延迟
            time.sleep(self.chunk_duration)
            
        logger.info("PCM文件模拟播放完成")
        
    def get_audio_data(self) -> np.ndarray:
        """获取完整的音频数据"""
        if self.audio_data is None:
            self.audio_data = self.load_audio_data()
        return self.audio_data.copy()
    
    def stop(self):
        """停止播放"""
        self.is_running = False

class MicrophoneInput(AudioInputBase):
    """麦克风实时输入"""
    
    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 0.1,
                 channels: int = 1, format_type: int = pyaudio.paInt16):
        super().__init__(sample_rate, chunk_duration)
        self.channels = channels
        self.format_type = format_type
        self.audio_queue = queue.Queue()
        self.audio_buffer = []
        self.pyaudio_instance = None
        self.stream = None
        
    def start(self, callback: Optional[Callable] = None):
        """开始麦克风录音"""
        try:
            import pyaudio
        except ImportError:
            raise ImportError("请安装pyaudio: pip install pyaudio")
            
        self.pyaudio_instance = pyaudio.PyAudio()
        self.callback = callback
        self.is_running = True
        
        # 打开音频流
        self.stream = self.pyaudio_instance.open(
            format=self.format_type,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._audio_callback if callback else None
        )
        
        logger.info(f"麦克风已启动，采样率: {self.sample_rate}Hz, "
                   f"块大小: {self.chunk_size}")
        
        if not callback:
            # 如果没有回调，启动一个线程来收集数据
            self.collect_thread = threading.Thread(target=self._collect_audio)
            self.collect_thread.daemon = True
            self.collect_thread.start()
            
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """音频回调函数"""
        if self.is_running and self.callback:
            # 转换为numpy数组
            audio_array = np.frombuffer(in_data, dtype=np.int16)
            audio_float = audio_array.astype(np.float32) / 32768.0
            
            self.callback(audio_float)
            
        return (in_data, pyaudio.paContinue)
    
    def _collect_audio(self):
        """收集音频数据到缓冲区"""
        while self.is_running and self.stream:
            try:
                # 读取音频数据
                audio_data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                audio_float = audio_array.astype(np.float32) / 32768.0
                
                self.audio_buffer.append(audio_float)
                self.audio_queue.put(audio_float)
                
            except Exception as e:
                logger.error(f"音频收集错误: {e}")
                break
                
    def get_audio_data(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """获取音频数据（阻塞方式）"""
        if not self.audio_buffer:
            return None
            
        return np.concatenate(self.audio_buffer)
    
    def get_recent_audio(self, duration: float = 1.0) -> Optional[np.ndarray]:
        """获取最近一段时间的音频"""
        if not self.audio_buffer:
            return None
            
        samples_needed = int(self.sample_rate * duration)
        total_samples = sum(len(chunk) for chunk in self.audio_buffer)
        
        if total_samples < samples_needed:
            return np.concatenate(self.audio_buffer)
            
        # 从后往前收集足够的采样点
        collected = []
        collected_samples = 0
        
        for chunk in reversed(self.audio_buffer):
            collected.append(chunk)
            collected_samples += len(chunk)
            
            if collected_samples >= samples_needed:
                break
                
        # 反转并连接
        collected.reverse()
        return np.concatenate(collected)
    
    def clear_buffer(self):
        """清空音频缓冲区"""
        self.audio_buffer.clear()
        
    def stop(self):
        """停止录音"""
        self.is_running = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            
        if self.pyaudio_instance:
            self.pyaudio_instance.terminate()
            
        logger.info("麦克风已停止")

class WavFileInput(AudioInputBase):
    """WAV文件输入"""
    
    def __init__(self, file_path: str, sample_rate: int = 16000):
        super().__init__(sample_rate)
        self.file_path = file_path
        self.audio_data = None
        
    def load_audio_data(self) -> np.ndarray:
        """加载WAV文件"""
        try:
            import wave
            import struct
        except ImportError:
            raise ImportError("wave模块是Python标准库的一部分，请检查安装")
            
        logger.info(f"正在加载WAV文件: {self.file_path}")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"WAV文件不存在: {self.file_path}")
            
        with wave.open(self.file_path, 'rb') as wav_file:
            # 获取WAV文件参数
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frame_rate = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            
            logger.info(f"WAV文件参数: {n_channels}通道, "
                       f"采样宽度: {sample_width}, 采样率: {frame_rate}")
            
            # 读取音频数据
            raw_data = wav_file.readframes(n_frames)
            
            # 根据采样宽度解析数据
            if sample_width == 2:
                fmt = f"{n_frames * n_channels}h"
                audio_int = struct.unpack(fmt, raw_data)
            elif sample_width == 1:
                fmt = f"{n_frames * n_channels}B"
                audio_int = struct.unpack(fmt, raw_data)
                # 将8位无符号转换为16位有符号
                audio_int = [(x - 128) * 256 for x in audio_int]
            else:
                raise ValueError(f"不支持的采样宽度: {sample_width}")
                
            # 转换为numpy数组
            audio_array = np.array(audio_int, dtype=np.int16)
            
            # 如果是立体声，转换为单声道
            if n_channels > 1:
                audio_array = audio_array.reshape(-1, n_channels).mean(axis=1)
                
            # 转换为浮点数
            audio_float = audio_array.astype(np.float32) / 32768.0
            
            # 如果需要重采样
            if frame_rate != self.sample_rate:
                logger.info(f"重采样: {frame_rate}Hz -> {self.sample_rate}Hz")
                from scipy import signal
                audio_float = signal.resample(
                    audio_float, 
                    int(len(audio_float) * self.sample_rate / frame_rate)
                )
                
            logger.info(f"WAV文件加载完成，长度: {len(audio_float)} 采样点，"
                       f"时长: {len(audio_float)/self.sample_rate:.2f}秒")
            
            return audio_float
            
    def start(self, callback: Optional[Callable] = None):
        """开始播放WAV文件"""
        if self.audio_data is None:
            self.audio_data = self.load_audio_data()
            
        self.is_running = True
        self.callback = callback
        
        if callback:
            thread = threading.Thread(target=self._simulate_stream)
            thread.daemon = True
            thread.start()
            
    def _simulate_stream(self):
        """模拟实时音频流"""
        total_samples = len(self.audio_data)
        chunk_samples = int(self.sample_rate * self.chunk_duration)
        
        for start in range(0, total_samples, chunk_samples):
            if not self.is_running:
                break
                
            end = min(start + chunk_samples, total_samples)
            chunk = self.audio_data[start:end]
            
            if len(chunk) > 0 and self.callback:
                self.callback(chunk)
                
            time.sleep(self.chunk_duration)
            
        logger.info("WAV文件模拟播放完成")
        
    def get_audio_data(self) -> np.ndarray:
        """获取完整的音频数据"""
        if self.audio_data is None:
            self.audio_data = self.load_audio_data()
        return self.audio_data.copy()
    
    def stop(self):
        """停止播放"""
        self.is_running = False

class AudioInputManager:
    """音频输入管理器"""
    
    INPUT_TYPES = {
        "pcm": PCMFileInput,
        "wav": WavFileInput,
        "mic": MicrophoneInput,
    }
    
    def __init__(self, input_type: str = "pcm", **kwargs):
        """
        初始化音频输入管理器
        
        Args:
            input_type: 输入类型，支持 "pcm", "wav", "mic"
            **kwargs: 输入类型的特定参数
        """
        input_type = input_type.lower()
        if input_type not in self.INPUT_TYPES:
            raise ValueError(f"不支持的输入类型: {input_type}。"
                           f"支持的输入类型: {list(self.INPUT_TYPES.keys())}")
        
        self.input_type = input_type
        self.audio_input = self.INPUT_TYPES[input_type](**kwargs)
        logger.info(f"音频输入初始化完成，类型: {input_type}")
        
    def start(self, callback: Optional[Callable] = None):
        """开始音频输入"""
        self.audio_input.start(callback)
        
    def stop(self):
        """停止音频输入"""
        self.audio_input.stop()
        
    def get_audio_data(self) -> np.ndarray:
        """获取音频数据"""
        return self.audio_input.get_audio_data()
    
    def record_for_duration(self, duration: float = 3.0) -> np.ndarray:
        """
        录制指定时长的音频
        
        Args:
            duration: 录制时长（秒）
            
        Returns:
            录制的音频数据
        """
        if self.input_type != "mic":
            raise ValueError("录制功能仅适用于麦克风输入")
            
        import pyaudio
        
        p = pyaudio.PyAudio()
        
        # 打开流
        stream = p.open(format=pyaudio.paInt16,
                       channels=1,
                       rate=self.audio_input.sample_rate,
                       input=True,
                       frames_per_buffer=self.audio_input.chunk_size)
        
        frames = []
        frames_to_record = int(duration * self.audio_input.sample_rate / self.audio_input.chunk_size)
        
        logger.info(f"开始录制，时长: {duration}秒")
        
        for _ in range(frames_to_record):
            data = stream.read(self.audio_input.chunk_size)
            frames.append(data)
            
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        # 转换数据
        audio_data = b''.join(frames)
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        audio_float = audio_array.astype(np.float32) / 32768.0
        
        logger.info(f"录制完成，获得 {len(audio_float)} 个采样点")
        
        return audio_float
    
    def get_input_info(self) -> Dict[str, Any]:
        """获取输入信息"""
        return {
            "input_type": self.input_type,
            "sample_rate": self.audio_input.sample_rate,
            "chunk_duration": self.audio_input.chunk_duration,
        }

# 工具函数
def load_pcm_file(file_path: str, sample_rate: int = 16000) -> np.ndarray:
    """快速加载PCM文件的工具函数"""
    input_mgr = AudioInputManager(input_type="pcm", file_path=file_path, 
                                 sample_rate=sample_rate)
    return input_mgr.get_audio_data()

def load_wav_file(file_path: str, sample_rate: int = 16000) -> np.ndarray:
    """快速加载WAV文件的工具函数"""
    input_mgr = AudioInputManager(input_type="wav", file_path=file_path,
                                 sample_rate=sample_rate)
    return input_mgr.get_audio_data()

# 音频处理工具
def normalize_audio(audio_data: np.ndarray) -> np.ndarray:
    """归一化音频"""
    if len(audio_data) == 0:
        return audio_data
        
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        return audio_data / max_val
    return audio_data

def trim_silence(audio_data: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """去除静音部分"""
    if len(audio_data) == 0:
        return audio_data
        
    # 计算能量
    energy = np.abs(audio_data)
    
    # 找到超过阈值的起始和结束位置
    above_threshold = energy > threshold
    indices = np.where(above_threshold)[0]
    
    if len(indices) == 0:
        return np.array([])
        
    start = indices[0]
    end = indices[-1] + 1
    
    return audio_data[start:end]

if __name__ == "__main__":
    # 示例1: 加载PCM文件
    # audio_data = load_pcm_file("demo1.pcm")
    
    # 示例2: 创建麦克风输入
    # mic_input = AudioInputManager(input_type="mic", sample_rate=16000)
    
    print("音频输入模块加载完成")