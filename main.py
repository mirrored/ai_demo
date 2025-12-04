# main.py
import numpy as np
import time
import sys
import os

# 获取当前文件的目录和父目录
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# 添加到Python路径
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# 导入模块
from tts.tts_manager import TTSManager, TTSProvider
from speech.stt_manager import STTManager
from input.audio_input import AudioInputManager, normalize_audio, trim_silence
from vad.vad_processor import VADManager, preprocess_audio_for_vad
from vad.vad_config import get_vad_config


def initialize_audio_input(audio_source, input_type="pcm", sample_rate=16000):
    """初始化音频输入"""
    print(f"正在初始化音频输入，类型: {input_type}")
    
    if isinstance(audio_source, str):
        # 如果是字符串，认为是文件路径
        audio_input = AudioInputManager(
            input_type=input_type,
            file_path=audio_source,
            sample_rate=sample_rate
        )
    elif isinstance(audio_source, np.ndarray):
        # 支持直接传入音频数组
        audio_input = AudioInputManager(
            input_type="pcm",
            sample_rate=sample_rate
        )
        # 直接把 numpy 数据写进去，避免再次读取文件
        audio_input.audio_input.audio_data = audio_source.astype(np.float32)
    elif isinstance(audio_source, AudioInputManager):
        # 如果已经是AudioInputManager实例，直接使用
        audio_input = audio_source
    else:
        raise ValueError("audio_source必须是文件路径或AudioInputManager实例")
    
    return audio_input


def preprocess_audio_data(audio_np, audio_preprocess=True):
    """音频数据预处理"""
    if audio_preprocess:
        print("正在进行音频预处理...")
        if normalize_audio is not None:
            audio_np = normalize_audio(audio_np)
            print("  音频归一化完成")
        
        if trim_silence is not None:
            original_length = len(audio_np)
            audio_np = trim_silence(audio_np, threshold=0.01)
            removed_ratio = (original_length - len(audio_np)) / original_length if original_length > 0 else 0
            print(f"  去除静音完成，减少比例: {removed_ratio:.1%}")
    
    return audio_np


def initialize_vad_processor(vad_config, sample_rate=16000):
    """初始化VAD处理器"""
    print("\n正在初始化VAD处理器...")
    
    if vad_config is None:
        vad_config = get_vad_config("default")
    
    vad_type = vad_config.get("vad_type", "silero")
    vad_kwargs = {k: v for k, v in vad_config.items() if k != "vad_type"}
    
    try:
        vad_manager = VADManager(vad_type=vad_type, **vad_kwargs)
        vad_info = vad_manager.get_processor_info()
        print(f"VAD处理器信息: {vad_info}")
    except Exception as e:
        print(f"VAD处理器初始化失败: {e}")
        print("尝试使用默认配置...")
        vad_manager = VADManager(vad_type="silero", sample_rate=sample_rate)
    
    return vad_manager, vad_config


def perform_vad_processing(vad_manager, audio_np, vad_config, sample_rate, min_speech_duration=0.5):
    """执行VAD处理"""
    print("\n开始语音活动检测(VAD)...")
    
    # 使用VAD处理器
    vad_result = vad_manager.process_audio(
        audio_np,
        threshold=vad_config.get("threshold", 0.5),
        min_speech_duration_ms=vad_config.get("min_speech_duration_ms", 250),
        min_silence_duration_ms=vad_config.get("min_silence_duration_ms", 100),
    )
    
    timestamps = vad_result['timestamps']
    combined_speech_audio = vad_result['speech_audio']
    
    if not timestamps:
        print("未检测到有效语音。")
        return None, None
    
    print(f"VAD检测完成，找到 {len(timestamps)} 段语音")
    print(f"语音时长: {vad_result['speech_duration']:.2f}s / "
          f"{vad_result['total_audio_duration']:.2f}s "
          f"({vad_result['speech_ratio']:.1%})")
    
    # 过滤过短的语音段
    if min_speech_duration > 0:
        filtered_timestamps = []
        for ts in timestamps:
            duration = (ts['end'] - ts['start']) / sample_rate
            if duration >= min_speech_duration:
                filtered_timestamps.append(ts)
        
        if len(filtered_timestamps) < len(timestamps):
            print(f"过滤掉 {len(timestamps) - len(filtered_timestamps)} 段过短的语音（<{min_speech_duration}s）")
            timestamps = filtered_timestamps
            
            # 重新提取语音片段
            if timestamps:
                combined_speech_audio = vad_manager.extract_speech_segments(audio_np, timestamps)
            else:
                print("过滤后没有有效的语音段。")
                return None, None
    
    print(f"合并后语音长度: {len(combined_speech_audio)} 采样点，"
          f"时长: {len(combined_speech_audio)/sample_rate:.2f}秒")
    
    return combined_speech_audio, timestamps


def initialize_stt_manager(stt_engine="whisper", stt_kwargs=None):
    """初始化STT管理器"""
    print(f"\n正在初始化STT引擎: {stt_engine}")
    
    if stt_kwargs is None:
        stt_kwargs = {}
    
    try:
        stt_manager = STTManager(engine=stt_engine, **stt_kwargs)
        engine_info = stt_manager.get_engine_info()
        print(f"STT引擎信息: {engine_info}")
    except Exception as e:
        print(f"STT引擎初始化失败: {e}")
        print("尝试使用默认whisper引擎...")
        stt_manager = STTManager(engine="whisper", model_name="base")
    
    return stt_manager


def initialize_tts_manager(tts_provider="pyttsx3", tts_kwargs=None):
    """初始化TTS管理器"""
    print(f"\n正在初始化TTS引擎: {tts_provider}")
    
    # 转换provider参数
    if tts_provider.lower() in ["pyttsx3", "ttsx3"]:
        provider = TTSProvider.PYTTSX3
    elif tts_provider.lower() in ["edge", "edge-tts"]:
        provider = TTSProvider.EDGE_TTS
    else:
        raise ValueError(f"不支持的TTS提供者: {tts_provider}")
    
    # 设置默认参数
    if tts_kwargs is None:
        tts_kwargs = {}
    
    # 根据provider设置不同的默认参数
    if provider == TTSProvider.PYTTSX3:
        tts_kwargs.setdefault('rate', 150)
        tts_kwargs.setdefault('volume', 1.0)
    elif provider == TTSProvider.EDGE_TTS:
        tts_kwargs.setdefault('voice', 'zh-CN-XiaoyiNeural')
        tts_kwargs.setdefault('rate', '+0%')
        tts_kwargs.setdefault('use_pyaudio', True)
    
    # 创建TTS管理器实例
    try:
        tts_manager = TTSManager(provider=tts_provider, **tts_kwargs)
    except Exception as e:
        print(f"TTS初始化失败: {e}")
        print("尝试使用pyttsx3作为备用...")
        tts_manager = TTSManager(provider="pyttsx3", rate=150, volume=1.0)
    
    return tts_manager


def transcribe_speech(stt_manager, combined_speech_audio, stt_engine="whisper"):
    """使用STT引擎进行语音转写"""
    print("\n开始语音转写...")
    start_time = time.time()
    
    # 根据不同的STT引擎传递不同的参数
    if stt_engine == "whisper":
        final_text = stt_manager.transcribe(
            combined_speech_audio,
            language='zh',
            task='transcribe'
        )
    elif stt_engine == "faster-whisper":
        # faster-whisper只需要language参数
        final_text = stt_manager.transcribe(
            combined_speech_audio,
            language='zh'
        )
    else:  # openai或其他引擎
        final_text = stt_manager.transcribe(
            combined_speech_audio
        )
    
    transcribe_time = time.time() - start_time
    print(f"转写完成，耗时: {transcribe_time:.2f}秒")
    
    return final_text


def synthesize_and_play_speech(tts_manager, text, label="识别结果"):
    """合成并播放语音"""
    print(f"\n准备播放{label}...")
    tts_manager.speak(text)
    return text


def process_audio_and_synthesize_speech(
    audio_source,
    input_type="pcm",
    stt_engine="whisper",
    stt_kwargs=None,
    tts_provider="pyttsx3",
    tts_kwargs=None,
    vad_config=None,
    audio_preprocess: bool = True,
    min_speech_duration: float = 0.5,
):
    """
    主处理函数：处理音频输入，进行VAD去噪，
    使用语音转写引擎转写，并通过TTS播放转写结果。
    
    Args:
        audio_source: 音频源，可以是文件路径或AudioInputManager实例
        input_type: 输入类型 ("pcm", "wav", "mic")
        stt_engine: STT引擎类型 ("whisper", "faster-whisper", "openai")
        stt_kwargs: STT引擎的额外参数
        tts_provider: TTS引擎 ("pyttsx3" 或 "edge-tts")
        tts_kwargs: TTS引擎的额外参数
        vad_config: VAD配置字典
        audio_preprocess: 是否预处理音频
        min_speech_duration: 最小语音时长（秒），过滤过短的语音段
    """
    try:
        # 1. 初始化音频输入
        audio_input = initialize_audio_input(audio_source, input_type)
        input_info = audio_input.get_input_info()
        print(f"音频输入信息: {input_info}")
        
        # 获取音频数据
        print("正在获取音频数据...")
        audio_np = audio_input.get_audio_data()
        
        if len(audio_np) == 0:
            print("音频数据为空！")
            return
        
        sample_rate = audio_input.audio_input.sample_rate
        print(f"获取到音频数据，长度: {len(audio_np)} 采样点，"
              f"时长: {len(audio_np)/sample_rate:.2f}秒")
        
        # 2. 音频预处理
        audio_np = preprocess_audio_data(audio_np, audio_preprocess)
        
        # 3. 初始化VAD处理器
        vad_manager, vad_config = initialize_vad_processor(vad_config, sample_rate)
        
        # 4. 进行VAD处理
        combined_speech_audio, timestamps = perform_vad_processing(
            vad_manager, audio_np, vad_config, sample_rate, min_speech_duration
        )
        
        if combined_speech_audio is None:
            return
        
        # 5. 初始化STT管理器
        stt_manager = initialize_stt_manager(stt_engine, stt_kwargs)
        
        # 6. 初始化TTS管理器
        tts_manager = initialize_tts_manager(tts_provider, tts_kwargs)
        
        # 7. 使用STT引擎进行语音转写
        final_text = transcribe_speech(stt_manager, combined_speech_audio, stt_engine)
        
        # 8. 打印并播放转写结果
        print("\n" + "="*50)
        print("转写结果：")
        print("="*50)
        print(final_text)
        
        # 将识别出的文字加入TTS播放队列
        synthesize_and_play_speech(tts_manager, final_text, "识别结果")
        
        # 9. 模拟后续大模型对话结果并播放
        print("\n模拟与大模型对话...")
        mock_llm_response = "好的，已明白您的意思。根据您刚才的语音内容，我已经完成了相关处理。"
        print(f"[大模型回复] {mock_llm_response}")
        
        # 确保大模型回复被加入队列
        synthesize_and_play_speech(tts_manager, mock_llm_response, "大模型回复")
        
        # 10. 等待所有TTS任务完成
        print("\n等待TTS播放完成...")
        tts_manager.wait_all()
        print("所有TTS任务已完成，队列已清空")
        
        # 给TTS一点时间完成最后的播放
        time.sleep(0.5)
        
    finally:
        # 11. 安全终止
        if 'tts_manager' in locals():
            tts_manager.stop()
        if 'audio_input' in locals():
            audio_input.stop()
    
    print("\n程序正常结束。")


# 新增：实时VAD处理函数
def process_realtime_audio_with_vad(
    sample_rate: int = 16000,
    record_duration: float = 10.0,
    vad_config: dict = None,
    **kwargs
):
    """
    实时录音并使用VAD处理
    
    Args:
        sample_rate: 采样率
        record_duration: 录音时长
        vad_config: VAD配置
        **kwargs: 其他参数
    """
    print(f"开始实时录音，时长: {record_duration}秒")
    
    if vad_config is None:
        vad_config = get_vad_config("realtime")
    
    # 创建音频输入
    audio_input = AudioInputManager(
        input_type="mic",
        sample_rate=sample_rate,
        chunk_duration=0.1  # 100ms块
    )
    
    # 创建实时VAD处理器
    from vad.vad_processor import RealTimeVAD, VADManager
    vad_manager = VADManager(**vad_config)
    realtime_vad = RealTimeVAD(vad_manager.vad_processor, buffer_duration=1.0)
    
    print("开始录音，按Ctrl+C停止...")
    
    try:
        audio_chunks = []
        vad_results = []
        
        # 开始录音
        def audio_callback(chunk):
            audio_chunks.append(chunk)
            
            # 实时VAD处理
            result = realtime_vad.process_chunk(chunk)
            vad_results.append(result)
            
            if result['has_speech']:
                print(f"检测到语音，时长: {result['speech_duration']:.2f}s")
        
        audio_input.start(callback=audio_callback)
        time.sleep(record_duration)
        
    except KeyboardInterrupt:
        print("\n用户中断录音")
    finally:
        audio_input.stop()
    
    if audio_chunks:
        audio_data = np.concatenate(audio_chunks)
        print(f"录音完成，总时长: {len(audio_data)/sample_rate:.2f}秒")
        
        # 使用录音数据进行完整处理
        process_audio_and_synthesize_speech(
            audio_source=audio_data,  # 明确使用关键字参数
            input_type='pcm',  # 使用pcm而不是mic，因为已经是数组数据了
            vad_config=vad_config,
            stt_engine=kwargs.get('stt_engine', 'faster-whisper'),
            tts_provider=kwargs.get('tts_provider', 'edge-tts'),
            tts_kwargs=kwargs.get('tts_kwargs', {}),
            stt_kwargs=kwargs.get('stt_kwargs', {}),
            audio_preprocess=kwargs.get('audio_preprocess', True),
            min_speech_duration=kwargs.get('min_speech_duration', 0.5)
        )


if __name__ == "__main__":
    # ============ 使用示例 ============
    
    # 示例1：使用PCM文件 + 默认VAD配置
    # print("示例1：处理PCM文件（默认VAD配置）")
    # process_audio_and_synthesize_speech(
    #     audio_source="demo1.pcm",
    #     input_type="pcm",
    #     stt_engine="faster-whisper",
    #     stt_kwargs={'model_name': 'base', 'device': 'cpu'},
    #     tts_provider="edge-tts",
    #     tts_kwargs={'voice': 'zh-CN-YunxiNeural', 'rate': '+0%'},
    #     vad_config=get_vad_config("default"),
    #     audio_preprocess=True,
    #     min_speech_duration=0.5
    # )
    
    # 示例2：使用敏感VAD配置
    # print("\n示例2：处理PCM文件（敏感VAD配置）")
    # process_audio_and_synthesize_speech(
    #     audio_source="demo1.pcm",
    #     input_type="pcm",
    #     stt_engine="whisper",
    #     stt_kwargs={'model_name': 'small'},
    #     tts_provider="pyttsx3",
    #     vad_config=get_vad_config("sensitive"),
    #     min_speech_duration=0.3  # 更短的语音段
    # )
    
    # 示例3：使用轻量级能量VAD
    # print("\n示例3：处理PCM文件（轻量级VAD）")
    # process_audio_and_synthesize_speech(
    #     audio_source="demo1.pcm",
    #     input_type="pcm",
    #     stt_engine="faster-whisper",
    #     tts_provider="pyttsx3",
    #     vad_config=get_vad_config("lightweight"),
    #     audio_preprocess=False  # 能量VAD不需要太多预处理
    # )
    
    # 示例4：实时录音处理
    print("\n示例4：实时录音处理")
    process_realtime_audio_with_vad(
        sample_rate=16000,
        record_duration=10.0,
        vad_config=get_vad_config("realtime"),
        stt_engine="faster-whisper",
        tts_provider="edge-tts",
        tts_kwargs={'voice': 'zh-CN-XiaoyiNeural'}
    )
