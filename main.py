# main.py
import numpy as np
import time
import sys
import os
import threading
import queue
from typing import List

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


def call_glm(prompt: str) -> str:
    """
    占位函数：把 prompt 发给 GLM-4.6 并返回模型回复字符串。
    请把这里替换为你现有的 GLM-4.6 调用逻辑（阻塞调用即可）。
    """
    # TODO: 替换为你的 GLM-4.6 调用接口
    # 示例 stub（回声）:
    return "（GLM 回复示例）：" + prompt

def _safe_text_contains_wakeword(text: str, wakeword: str = "小苏小苏") -> bool:
    """简单且健壮的唤醒词匹配：去掉空白并做直接包含检测"""
    if not text:
        return False
    txt = "".join(text.split()).lower()
    ww = "".join(wakeword.split()).lower()
    return ww in txt

def process_realtime_audio_with_vad(
    sample_rate: int = 16000,
    record_duration: float = 3600.0,   # 运行时长（秒），默认长时间运行
    vad_config: dict = None,
    stt_engine: str = "faster-whisper",
    stt_kwargs: dict = None,
    tts_provider: str = "edge-tts",
    tts_kwargs: dict = None,
    wakeword: str = "小苏小苏",
    active_timeout: float = 12.0,      # 激活态无语音等待的超时时间（秒）
):
    """
    实时唤醒 + 对话主循环（替代旧实现）。
    说明：本函数会长期运行，直到手动停止（Ctrl+C）。
    """
    print(f"[实时] 启动实时唤醒线程，采样率={sample_rate}Hz，record_duration={record_duration}s")

    # 准备输入 / VAD / STT / TTS
    if vad_config is None:
        vad_config = get_vad_config("realtime")

    # 初始化音频输入（麦克风）
    audio_input = AudioInputManager(
        input_type="mic",
        sample_rate=sample_rate,
        chunk_duration=0.1
    )

    # 初始化VAD 和 RealTimeVAD wrapper
    from vad.vad_processor import RealTimeVAD, VADManager
    vad_manager = VADManager(**vad_config)
    realtime_vad = RealTimeVAD(vad_manager.vad_processor, buffer_duration=1.0)

    # 初始化 STT / TTS 管理器（保留现有初始化函数）
    stt_manager = initialize_stt_manager(stt_engine, stt_kwargs or {})
    tts_manager = initialize_tts_manager(tts_provider, tts_kwargs or {})

    # 状态机
    STATE_WAITING = "waiting"
    STATE_ACTIVE = "active"
    state = STATE_WAITING
    last_activity_ts = 0.0

    # 用于收集当前语音段的缓冲（由回调写）
    chunk_lock = threading.Lock()
    current_segment_chunks: List[np.ndarray] = []

    # 队列用于把已完结的语音段发给工作线程处理（转写/LLM/TTS）
    segment_queue: "queue.Queue[np.ndarray]" = queue.Queue()

    stop_flag = threading.Event()

    # 工作线程：消费已结束的语音段并处理
    def worker_thread():
        nonlocal state, last_activity_ts
        while not stop_flag.is_set():
            try:
                segment_audio = segment_queue.get(timeout=0.5)
            except queue.Empty:
                # 检查是否要因为超时切回等待状态
                if state == STATE_ACTIVE and (time.time() - last_activity_ts) > active_timeout:
                    print("[状态] 激活态超时，无新语音，回到等待唤醒")
                    state = STATE_WAITING
                continue

            if segment_audio is None:
                continue

            # 转写（阻塞）
            try:
                # 你已有的 STTManager 接口：transcribe(audio_np, ...)
                # faster-whisper 可能需要 (audio, language='zh', task='transcribe')
                if stt_engine == "whisper":
                    text = stt_manager.transcribe(segment_audio, language='zh', task='transcribe')
                else:
                    text = stt_manager.transcribe(segment_audio, language='zh')
            except Exception as e:
                print(f"[错误] STT 转写失败: {e}")
                text = ""

            print(f"[转写结果] {text}")

            # 状态：等待唤醒态 -> 检测唤醒词
            if state == STATE_WAITING:
                if _safe_text_contains_wakeword(text, wakeword):
                    print("[唤醒] 检测到唤醒词，进入激活态")
                    state = STATE_ACTIVE
                    last_activity_ts = time.time()

                    # 播放“我在”
                    try:
                        tts_manager.speak("我在")
                        # 不阻塞 worker；如果你的 TTSManager.speak 会阻塞，考虑把它放到新的线程中
                    except Exception as e:
                        print(f"[错误] TTS 播放“我在”失败: {e}")
                else:
                    # 没唤醒，忽略
                    print("[等待] 未检测到唤醒词")
                continue

            # 状态：激活态 -> 发送给 LLM
            if state == STATE_ACTIVE:
                last_activity_ts = time.time()

                # 将转写后的文本发给 LLM，得到回复
                try:
                    llm_reply = call_glm(text)
                except Exception as e:
                    print(f"[错误] 调用 LLM 失败: {e}")
                    llm_reply = "抱歉，我处理时出错了。"

                print(f"[GLM 回复] {llm_reply}")

                # TTS 播放 LLM 回复（不在主线程阻塞）
                try:
                    tts_manager.speak(llm_reply)
                except Exception as e:
                    print(f"[错误] TTS 播放失败: {e}")

                # 继续保持激活态（直到超时）
                continue

        print("[worker] 停止")

    # 音频回调（来自 AudioInputManager）
    def audio_callback(chunk: np.ndarray):
        """
        1) 实时传 chunk 给 realtime_vad.process_chunk，得到 {has_speech, end_of_speech, ...}
        2) 如果 has_speech -> 把 chunk 加入 current_segment_chunks
        3) 如果 end_of_speech -> 把当前段合并后放入 segment_queue，并清空缓冲
        """
        nonlocal current_segment_chunks

        try:
            result = realtime_vad.process_chunk(chunk)
        except Exception as e:
            # 如果VAD处理抛错，直接丢弃本块
            print(f"[VAD错误] {e}")
            return

        has_speech = bool(result.get("has_speech", False))
        end_of_speech = bool(result.get("end_of_speech", False) or result.get("is_final", False))

        if has_speech:
            with chunk_lock:
                current_segment_chunks.append(chunk)

        if end_of_speech:
            # 合并当前段并排入队列处理
            with chunk_lock:
                if current_segment_chunks:
                    try:
                        seg = np.concatenate(current_segment_chunks)
                    except Exception:
                        # 如果只有一个 chunk，直接用它
                        if len(current_segment_chunks) == 1:
                            seg = current_segment_chunks[0]
                        else:
                            seg = np.concatenate([np.asarray(c) for c in current_segment_chunks if c is not None])
                    current_segment_chunks = []
                    print(f"[VAD] 语音段结束，长度 {len(seg)} 采样点，排入处理队列")
                    segment_queue.put(seg)
                else:
                    # 没缓冲但 VAD 说结束，忽略
                    pass

    # 启动 worker
    worker = threading.Thread(target=worker_thread, daemon=True)
    worker.start()

    # 启动麦克风输入
    try:
        audio_input.start(callback=audio_callback)
        print("[麦克风] 已启动，开始监听（按 Ctrl+C 停止）")
        start_ts = time.time()
        # 主循环：运行 record_duration 秒或直到 KeyboardInterrupt
        while True:
            time.sleep(0.5)
            if 0 < record_duration < (time.time() - start_ts):
                print("[主] 达到预设运行时长，停止。")
                break
    except KeyboardInterrupt:
        print("\n[用户] KeyboardInterrupt，停止所有服务...")
    finally:
        # 停止流程
        stop_flag.set()
        try:
            audio_input.stop()
        except Exception:
            pass
        # 放一个空任务以便 worker 快速退出
        try:
            segment_queue.put(None)
        except Exception:
            pass
        # 等待 worker 结束
        worker.join(timeout=2.0)
        # 停止 TTS
        try:
            tts_manager.wait_all()
            tts_manager.stop()
        except Exception:
            pass

    print("[主] 实时唤醒服务已退出。")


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
