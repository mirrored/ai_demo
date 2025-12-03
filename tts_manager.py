# tts_manager.py
import queue
import threading
import time
import os
import sys
import subprocess
import asyncio
import tempfile
from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional, List, Union

class TTSProvider(Enum):
    """TTS引擎提供者"""
    PYTTSX3 = "pyttsx3"
    EDGE_TTS = "edge-tts"

class TTSBase(ABC):
    """TTS基类，定义通用接口"""
    
    @abstractmethod
    def speak(self, text: str) -> bool:
        """播放文本语音"""
        pass
    
    @abstractmethod
    def cleanup(self):
        """清理资源"""
        pass
    
    def get_available_voices(self) -> List[str]:
        """获取可用语音列表"""
        return []

class PyTTSX3Engine(TTSBase):
    """pyttsx3引擎实现"""
    
    def __init__(self, rate: int = 150, volume: float = 1.0, voice: Optional[str] = None):
        """
        初始化pyttsx3引擎
        
        Args:
            rate: 语速
            volume: 音量 (0.0-1.0)
            voice: 语音ID (可选)
        """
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
                        break
                        
            print(f"pyttsx3初始化成功")
            
        except Exception as e:
            print(f"pyttsx3初始化失败: {e}")
            raise
    
    def speak(self, text: str) -> bool:
        """播放文本语音"""
        try:
            self.engine.say(text)
            self.engine.runAndWait()
            return True
        except Exception as e:
            print(f"pyttsx3播放失败: {e}")
            return False
    
    def cleanup(self):
        """清理资源"""
        try:
            if hasattr(self, 'engine') and self.engine:
                self.engine.stop()
                del self.engine
        except:
            pass
    
    def get_available_voices(self) -> List[str]:
        """获取可用语音列表"""
        try:
            voices = self.engine.getProperty('voices')
            return [f"{v.name} ({v.id})" for v in voices]
        except:
            return []

class EdgeTTSClient(TTSBase):
    """edge-tts引擎实现"""
    
    def __init__(self, 
                 voice: str = "zh-CN-XiaoyiNeural",
                 rate: str = "+0%",
                 volume: str = "+0%",
                 play_with_ffplay: bool = True,
                 ffplay_path: Optional[str] = None,
                 use_pyaudio: bool = False,
                 use_simpleaudio: bool = False,
                 convert_to_wav: bool = True):
        """
        初始化edge-tts客户端
        
        Args:
            voice: 语音名称，默认使用中文语音
            rate: 语速调整 (+/-百分比)
            volume: 音量调整 (+/-百分比)
            play_with_ffplay: 是否使用ffplay播放
            ffplay_path: ffplay完整路径
            use_pyaudio: 是否使用pyaudio播放（备选方案）
            use_simpleaudio: 是否使用simpleaudio播放
            convert_to_wav: 是否将MP3转换为WAV供simpleaudio使用
        """
        try:
            import edge_tts
            self.edge_tts = edge_tts
            self.voice = voice
            self.rate = rate
            self.volume = volume
            self.play_with_ffplay = play_with_ffplay
            self.ffplay_path = ffplay_path
            self.use_pyaudio = use_pyaudio
            self.use_simpleaudio = use_simpleaudio
            self.convert_to_wav = convert_to_wav
            
            # 检查音频库
            self._check_audio_libraries()
            
            # 检测ffplay
            if play_with_ffplay:
                self._check_ffplay()
            
            print(f"edge-tts初始化成功，语音: {voice}")
            
        except ImportError as e:
            print(f"edge-tts导入失败: {e}")
            print("请安装: pip install edge-tts")
            raise
        except Exception as e:
            print(f"edge-tts初始化失败: {e}")
            raise
    
    def _check_audio_libraries(self):
        """检查音频播放库"""
        # 检查pydub（用于格式转换）
        try:
            import pydub
            self.pydub = pydub
            self.has_pydub = True
            print("✓ pydub可用，支持音频格式转换")
        except ImportError:
            self.has_pydub = False
            print("✗ pydub未安装，某些功能受限")
            print("安装: pip install pydub")
        
        # 检查simpleaudio
        if self.use_simpleaudio:
            try:
                import simpleaudio
                self.simpleaudio = simpleaudio
                self.has_simpleaudio = True
                print("✓ simpleaudio可用")
            except ImportError:
                self.has_simpleaudio = False
                print("✗ simpleaudio未安装")
                print("安装: pip install simpleaudio")
        
        # 检查pyaudio
        if self.use_pyaudio:
            try:
                import pyaudio
                import wave
                self.pyaudio = pyaudio
                self.wave = wave
                self.has_pyaudio = True
                print("✓ pyaudio可用")
            except ImportError:
                self.has_pyaudio = False
                print("✗ pyaudio未安装")
                print("安装: pip install pyaudio")
    
    def _check_ffplay(self):
        """检查ffplay是否可用"""
        try:
            if self.ffplay_path and os.path.exists(self.ffplay_path):
                cmd = [self.ffplay_path, "-version"]
            else:
                cmd = ["ffplay", "-version"]
            
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            )
            
            if result.returncode == 0:
                print("✓ ffplay检测成功")
                return True
            else:
                print(f"✗ ffplay检测失败: {result.stderr.decode('utf-8', errors='ignore')}")
                return False
                
        except FileNotFoundError:
            print("✗ ffplay未找到，请安装ffmpeg或指定ffplay路径")
            print("下载: https://ffmpeg.org/download.html")
            return False
        except Exception as e:
            print(f"ffplay检查出错: {e}")
            return False
    
    def _convert_mp3_to_wav(self, mp3_path: str) -> Optional[str]:
        """将MP3转换为WAV格式"""
        if not self.has_pydub:
            return None
            
        try:
            from pydub import AudioSegment
            
            # 创建临时WAV文件
            temp_fd, wav_path = tempfile.mkstemp(suffix='.wav')
            os.close(temp_fd)
            
            # 转换MP3到WAV
            audio = AudioSegment.from_mp3(mp3_path)
            audio.export(wav_path, format="wav")
            
            return wav_path
        except Exception as e:
            print(f"MP3转WAV失败: {e}")
            return None
    
    def _play_with_pyaudio(self, audio_file: str) -> bool:
        """使用pyaudio播放音频文件"""
        if not hasattr(self, 'has_pyaudio') or not self.has_pyaudio:
            return False
            
        try:
            # 如果是MP3文件，先转换
            if audio_file.endswith('.mp3') and self.has_pydub:
                wav_file = self._convert_mp3_to_wav(audio_file)
                if wav_file:
                    audio_file = wav_file
                else:
                    print("MP3转WAV失败，无法使用pyaudio播放")
                    return False
            
            import wave
            import pyaudio
            
            # 打开音频文件
            wf = wave.open(audio_file, 'rb')
            
            # 初始化pyaudio
            p = pyaudio.PyAudio()
            
            # 打开音频流
            stream = p.open(
                format=p.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True
            )
            
            # 读取并播放数据
            data = wf.readframes(1024)
            while data:
                stream.write(data)
                data = wf.readframes(1024)
            
            # 清理
            stream.stop_stream()
            stream.close()
            p.terminate()
            wf.close()
            
            # 清理临时文件
            if wav_file and os.path.exists(wav_file):
                os.unlink(wav_file)
            
            return True
            
        except Exception as e:
            print(f"pyaudio播放失败: {e}")
            return False
    
    def _play_with_simpleaudio(self, audio_file: str) -> bool:
        """使用simpleaudio播放音频文件"""
        if not hasattr(self, 'has_simpleaudio') or not self.has_simpleaudio:
            return False
            
        try:
            import simpleaudio
            
            # 如果是MP3文件，先转换为WAV
            wav_file = None
            if audio_file.endswith('.mp3'):
                if self.has_pydub and self.convert_to_wav:
                    wav_file = self._convert_mp3_to_wav(audio_file)
                    if wav_file:
                        audio_file = wav_file
                    else:
                        print("MP3转WAV失败，无法使用simpleaudio播放")
                        return False
                else:
                    print("simpleaudio需要WAV文件，但未启用转换或pydub不可用")
                    return False
            
            # 播放WAV文件
            wave_obj = simpleaudio.WaveObject.from_wave_file(audio_file)
            play_obj = wave_obj.play()
            play_obj.wait_done()
            
            # 清理临时文件
            if wav_file and os.path.exists(wav_file):
                os.unlink(wav_file)
                
            return True
            
        except Exception as e:
            print(f"simpleaudio播放失败: {e}")
            return False
    
    def _play_with_ffplay(self, audio_file: str) -> bool:
        """使用ffplay播放音频文件"""
        try:
            if self.ffplay_path and os.path.exists(self.ffplay_path):
                ffplay_cmd = self.ffplay_path
            else:
                ffplay_cmd = "ffplay"
            
            cmd = [
                ffplay_cmd,
                "-nodisp",  # 不显示窗口
                "-autoexit",  # 播放完成后自动退出
                "-loglevel", "quiet",  # 减少日志输出
                audio_file
            ]
            
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            )
            return True
            
        except FileNotFoundError:
            print("ffplay未找到")
            return False
        except Exception as e:
            print(f"ffplay播放失败: {e}")
            return False
    
    def _play_audio_file(self, audio_file: str) -> bool:
        """播放音频文件的通用方法，按优先级尝试不同播放方式"""
        # 方法1: 使用ffplay（如果启用）
        if self.play_with_ffplay and self._play_with_ffplay(audio_file):
            return True
        
        # 方法2: 使用pyaudio（如果启用）
        if self.use_pyaudio and self._play_with_pyaudio(audio_file):
            return True
        
        # 方法3: 使用simpleaudio（如果启用）
        if self.use_simpleaudio and self._play_with_simpleaudio(audio_file):
            return True
        
        # 方法4: 使用系统默认播放器（最后的手段）
        return self._play_with_system_player(audio_file)
    
    def _play_with_system_player(self, audio_file: str) -> bool:
        """使用系统默认播放器"""
        try:
            if sys.platform == "win32":
                os.startfile(audio_file)
                # Windows会打开默认播放器，但不会等待播放完成
                time.sleep(3)  # 等待3秒，假设音频长度
                return True
            elif sys.platform == "darwin":  # macOS
                subprocess.run(["afplay", audio_file])
                return True
            else:  # Linux
                subprocess.run(["aplay", audio_file])
                return True
        except Exception as e:
            print(f"系统播放器失败: {e}")
            return False
    
    async def _async_speak(self, text: str) -> bool:
        """异步播放语音"""
        temp_path = None
        try:
            # 创建临时MP3文件
            temp_fd, temp_path = tempfile.mkstemp(suffix='.mp3')
            os.close(temp_fd)  # 关闭文件描述符，我们只需要路径
            
            # 生成语音文件
            communicate = self.edge_tts.Communicate(
                text=text, 
                voice=self.voice,
                rate=self.rate,
                volume=self.volume
            )
            
            await communicate.save(temp_path)
            
            # 播放语音
            success = self._play_audio_file(temp_path)
            
            return success
            
        except Exception as e:
            print(f"edge-tts处理失败: {e}")
            return False
        finally:
            # 清理临时文件
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except:
                    pass
    
    def speak(self, text: str) -> bool:
        """同步播放语音"""
        try:
            # 在新的事件循环中运行
            if sys.platform == "win32":
                # Windows需要特殊处理
                asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
            
            return asyncio.run(self._async_speak(text))
        except RuntimeError:
            # 如果已经有一个事件循环在运行
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(self._async_speak(text))
            finally:
                loop.close()
        except Exception as e:
            print(f"edge-tts运行失败: {e}")
            return False
    
    def cleanup(self):
        """edge-tts不需要特殊清理"""
        pass
    
    def get_available_voices(self) -> List[str]:
        """获取可用的edge-tts语音列表"""
        try:
            # 注意：获取语音列表需要网络连接
            import asyncio
            
            async def list_voices():
                voices = await self.edge_tts.list_voices()
                return [f"{v['ShortName']} - {v['Locale']}" for v in voices if 'zh' in v['Locale']]
            
            # 只返回中文语音
            chinese_voices = asyncio.run(list_voices())
            return chinese_voices
        except:
            # 返回一些常用的中文语音
            return [
                "zh-CN-XiaoxiaoNeural - 女声",
                "zh-CN-XiaoyiNeural - 女声",
                "zh-CN-YunjianNeural - 男声",
                "zh-CN-YunxiNeural - 男声",
                "zh-CN-YunxiaNeural - 男声",
                "zh-CN-YunyangNeural - 男声",
                "zh-CN-liaoning-XiaobeiNeural - 东北口音",
                "zh-CN-shaanxi-XiaoniNeural - 陕西口音"
            ]

class TTSManager:
    """TTS管理器，管理后台播放线程"""
    
    def __init__(self, 
                 provider: Union[TTSProvider, str] = TTSProvider.PYTTSX3,
                 **engine_kwargs):
        """
        初始化TTS管理器
        
        Args:
            provider: TTS提供者 (PYTTSX3 或 EDGE_TTS) 或字符串
            **engine_kwargs: 传递给TTS引擎的参数
        """
        self.tts_queue = queue.Queue()
        self.stop_event = threading.Event()
        
        # 处理provider参数
        if isinstance(provider, str):
            if provider.lower() in ["pyttsx3", "ttsx3"]:
                self.provider = TTSProvider.PYTTSX3
            elif provider.lower() in ["edge", "edge-tts"]:
                self.provider = TTSProvider.EDGE_TTS
            else:
                raise ValueError(f"不支持的TTS提供者: {provider}")
        else:
            self.provider = provider
            
        self.engine_kwargs = engine_kwargs
        
        # 根据provider创建TTS引擎实例
        self.tts_engine = self._create_tts_engine()
        
        # 启动工作线程
        self.worker_thread = threading.Thread(target=self._tts_worker)
        self.worker_thread.daemon = True
        self.worker_thread.start()
        
        print(f"TTS管理器已初始化，使用引擎: {self.provider.value}")
    
    def _create_tts_engine(self) -> TTSBase:
        """创建TTS引擎实例"""
        try:
            if self.provider == TTSProvider.PYTTSX3:
                return PyTTSX3Engine(**self.engine_kwargs)
            elif self.provider == TTSProvider.EDGE_TTS:
                return EdgeTTSClient(**self.engine_kwargs)
            else:
                raise ValueError(f"不支持的TTS提供者: {self.provider}")
        except Exception as e:
            print(f"创建TTS引擎失败: {e}")
            print("将尝试使用备用引擎...")
            
            # 如果edge-tts失败，尝试回退到pyttsx3
            if self.provider == TTSProvider.EDGE_TTS:
                print("尝试使用pyttsx3作为备用引擎...")
                try:
                    return PyTTSX3Engine(**self.engine_kwargs)
                except:
                    pass
            
            raise
    
    def _tts_worker(self):
        """TTS工作线程"""
        while not self.stop_event.is_set():
            try:
                # 从队列获取文本
                text = self.tts_queue.get(timeout=0.5)
                
                if text is None:
                    # 终止信号
                    self.tts_queue.task_done()
                    break
                
                # 缩短显示文本
                display_text = text[:50] + "..." if len(text) > 50 else text
                print(f"\n[TTS准备播放] {display_text}")
                
                # 使用TTS引擎播放
                start_time = time.time()
                
                success = self.tts_engine.speak(text)
                
                if success:
                    end_time = time.time()
                    print(f"[TTS播放完成]，耗时: {end_time - start_time:.2f}秒")
                else:
                    print("[TTS播放失败]")
                
                self.tts_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"TTS播放出错: {e}")
                if not self.tts_queue.empty():
                    self.tts_queue.task_done()
        
        print("TTS工作线程退出")
    
    def speak(self, text: str):
        """添加文本到播放队列"""
        self.tts_queue.put(text)
    
    def wait_all(self):
        """等待所有TTS任务完成"""
        self.tts_queue.join()
    
    def stop(self, wait: bool = True):
        """停止TTS管理器
        
        Args:
            wait: 是否等待当前任务完成
        """
        print("正在停止TTS管理器...")
        
        if wait:
            # 等待队列完成
            self.tts_queue.join()
        
        # 设置停止事件
        self.stop_event.set()
        
        # 发送终止信号到队列
        try:
            self.tts_queue.put_nowait(None)
        except queue.Full:
            pass
        
        # 等待线程结束
        self.worker_thread.join(timeout=2.0)
        
        # 清理引擎资源
        if hasattr(self, 'tts_engine'):
            self.tts_engine.cleanup()
        
        print("TTS管理器已停止")
    
    def is_running(self) -> bool:
        """检查是否正在运行"""
        return self.worker_thread.is_alive()
    
    def get_available_voices(self) -> List[str]:
        """获取可用语音列表"""
        return self.tts_engine.get_available_voices()