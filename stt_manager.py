# speech_to_text.py
import whisper
import torch
from typing import Optional, Dict, Any, Union, List
import numpy as np
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpeechToTextBase:
    """语音转文字基类"""
    def __init__(self, model_name: str = "base", device: Optional[str] = None, **kwargs):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.kwargs = kwargs
    
    def load_model(self):
        """加载模型（需要子类实现）"""
        raise NotImplementedError
    
    def transcribe(self, audio_data: Union[np.ndarray, str], **kwargs) -> str:
        """转写语音（需要子类实现）"""
        raise NotImplementedError
    
    def __call__(self, audio_data: Union[np.ndarray, str], **kwargs) -> str:
        """调用转写方法"""
        return self.transcribe(audio_data, **kwargs)

class WhisperSTT(SpeechToTextBase):
    """使用OpenAI Whisper进行语音转文字"""
    
    def __init__(self, model_name: str = "base", device: Optional[str] = None, **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.load_model()
    
    def load_model(self):
        """加载Whisper模型"""
        logger.info(f"正在加载Whisper模型 ({self.model_name}) 到设备: {self.device}")
        self.model = whisper.load_model(
            self.model_name, 
            device=self.device
        )
        logger.info(f"Whisper模型加载完成")
    
    def transcribe(self, audio_data: Union[np.ndarray, str], **kwargs) -> str:
        """
        转写语音
        
        Args:
            audio_data: 音频数据，可以是numpy数组或文件路径
            **kwargs: 额外的转写参数
            
        Returns:
            转写后的文本
        """
        if self.model is None:
            self.load_model()
        
        # 合并默认参数和传入参数
        transcribe_kwargs = {
            'language': 'zh',
            'task': 'transcribe',
            'fp16': (self.device == "cuda"),
            'verbose': False,  # 不打印进度信息
        }
        transcribe_kwargs.update(kwargs)
        
        logger.info("开始语音转写...")
        
        try:
            result = self.model.transcribe(audio_data, **transcribe_kwargs)
            text = result.get("text", "").strip()
            logger.info(f"转写完成，文本长度: {len(text)}")
            
            # 记录置信度信息（如果存在）
            if 'segments' in result and result['segments']:
                avg_confidence = np.mean([seg['confidence'] for seg in result['segments']])
                logger.info(f"平均置信度: {avg_confidence:.3f}")
            
            return text
            
        except Exception as e:
            logger.error(f"语音转写失败: {e}")
            raise

class OpenAISTT(SpeechToTextBase):
    """使用OpenAI API进行语音转文字（需要API密钥）"""
    
    def __init__(self, model_name: str = "whisper-1", api_key: Optional[str] = None, **kwargs):
        super().__init__(model_name, device="api", **kwargs)
        self.api_key = api_key
        self.client = None
        
    def load_model(self):
        """初始化OpenAI客户端"""
        try:
            from openai import OpenAI
            if not self.api_key:
                raise ValueError("OpenAI API密钥未提供")
            
            self.client = OpenAI(api_key=self.api_key)
            logger.info(f"OpenAI客户端初始化完成，使用模型: {self.model_name}")
        except ImportError:
            raise ImportError("请安装openai包: pip install openai")
    
    def transcribe(self, audio_data: Union[np.ndarray, str], **kwargs) -> str:
        """
        使用OpenAI API转写语音
        
        Args:
            audio_data: 音频数据，可以是numpy数组或文件路径
            **kwargs: 额外的API参数
            
        Returns:
            转写后的文本
        """
        if self.client is None:
            self.load_model()
        
        import tempfile
        import soundfile as sf
        
        try:
            # 如果输入的是numpy数组，先保存为临时文件
            if isinstance(audio_data, np.ndarray):
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmpfile:
                    sf.write(tmpfile.name, audio_data, 16000)
                    audio_path = tmpfile.name
            else:
                audio_path = audio_data
            
            # 调用OpenAI API
            with open(audio_path, 'rb') as audio_file:
                response = self.client.audio.transcriptions.create(
                    model=self.model_name,
                    file=audio_file,
                    language='zh',
                    **kwargs
                )
            
            text = response.text.strip()
            logger.info(f"OpenAI API转写完成，文本长度: {len(text)}")
            return text
            
        except Exception as e:
            logger.error(f"OpenAI API转写失败: {e}")
            raise

class FasterWhisperSTT(SpeechToTextBase):
    """使用Faster-Whisper（更快的Whisper实现）"""
    
    def __init__(self, model_name: str = "base", device: Optional[str] = None, **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.load_model()
    
    def load_model(self):
        """加载Faster-Whisper模型"""
        try:
            from faster_whisper import WhisperModel
            logger.info(f"正在加载Faster-Whisper模型 ({self.model_name}) 到设备: {self.device}")
            
            compute_type = "float16" if self.device == "cuda" else "int8"
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=compute_type,
                **self.kwargs
            )
            logger.info(f"Faster-Whisper模型加载完成")
        except ImportError:
            raise ImportError("请安装faster-whisper包: pip install faster-whisper")
    
    def transcribe(self, audio_data: Union[np.ndarray, str], language: str = "zh", **kwargs) -> str:
        """
        使用Faster-Whisper转写
        
        Args:
            audio_data: 音频数据
            language: 语言代码，默认中文
            **kwargs: 其他参数
        """
        if self.model is None:
            self.load_model()
        
        try:
            # 准备faster-whisper的参数
            transcribe_kwargs = {
                'beam_size': 5,
                'best_of': 5,
                'temperature': (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                'vad_filter': True,  # 启用VAD过滤，但我们已经做了VAD
                'vad_parameters': {
                    'min_silence_duration_ms': 500,
                    'threshold': 0.5,
                }
            }
            
            # 更新用户自定义参数
            transcribe_kwargs.update(kwargs)
            
            # 移除可能冲突的参数
            transcribe_kwargs.pop('task', None)  # faster-whisper没有task参数
            transcribe_kwargs.pop('fp16', None)  # 已经在model初始化时设置了
            transcribe_kwargs.pop('verbose', None)
            
            logger.info(f"使用Faster-Whisper进行转写，语言: {language}")
            segments, info = self.model.transcribe(
                audio_data,
                language=language,
                **transcribe_kwargs
            )
            
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text)
            
            text = " ".join(text_parts).strip()
            logger.info(f"Faster-Whisper转写完成，检测语言: {info.language}，"
                       f"文本长度: {len(text)}，耗时: {info.duration:.2f}秒")
            return text
            
        except Exception as e:
            logger.error(f"Faster-Whisper转写失败: {e}")
            raise

class STTManager:
    """语音转文字管理器，支持多种引擎"""
    
    # 支持的引擎类型
    ENGINES = {
        "whisper": WhisperSTT,
        "openai": OpenAISTT,
        "faster-whisper": FasterWhisperSTT,
    }
    
    def __init__(self, engine: str = "whisper", **kwargs):
        """
        初始化STT管理器
        
        Args:
            engine: 引擎类型，支持 "whisper", "openai", "faster-whisper"
            **kwargs: 引擎特定的参数
        """
        engine = engine.lower()
        if engine not in self.ENGINES:
            raise ValueError(f"不支持的STT引擎: {engine}。支持的引擎: {list(self.ENGINES.keys())}")
        
        logger.info(f"初始化STT引擎: {engine}")
        self.engine_name = engine
        self.stt_engine = self.ENGINES[engine](**kwargs)
        logger.info(f"STT引擎初始化完成")
    
    def transcribe(self, audio_data: Union[np.ndarray, str], **kwargs) -> str:
        """
        转写语音
        
        Args:
            audio_data: 音频数据，可以是numpy数组或文件路径
            **kwargs: 额外的转写参数
            
        Returns:
            转写后的文本
        """
        return self.stt_engine.transcribe(audio_data, **kwargs)
    
    def __call__(self, audio_data: Union[np.ndarray, str], **kwargs) -> str:
        """调用转写方法"""
        return self.transcribe(audio_data, **kwargs)
    
    def get_engine_info(self) -> Dict[str, Any]:
        """获取引擎信息"""
        return {
            "engine": self.engine_name,
            "model_name": self.stt_engine.model_name,
            "device": self.stt_engine.device,
        }

# 工具函数
def get_available_engines() -> List[str]:
    """获取可用的引擎列表"""
    return list(STTManager.ENGINES.keys())

def create_stt_engine(engine: str = "whisper", **kwargs) -> SpeechToTextBase:
    """创建STT引擎实例"""
    return STTManager(engine=engine, **kwargs).stt_engine

# 示例使用
if __name__ == "__main__":
    # 示例1: 使用默认Whisper
    stt = STTManager(engine="whisper", model_name="base")
    # audio_data = ... # 加载音频数据
    # text = stt.transcribe(audio_data)
    
    # 示例2: 使用Faster-Whisper（更快）
    # stt_faster = STTManager(engine="faster-whisper", model_name="base")
    
    # 示例3: 使用OpenAI API（需要网络）
    # stt_openai = STTManager(engine="openai", model_name="whisper-1", api_key="your-api-key")
    
    print("可用的STT引擎:", get_available_engines())