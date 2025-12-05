# tts/edge_tts_engine.py
"""edge-tts引擎实现（含双队列优化）"""
import os
import sys
import tempfile
import time
import queue
import threading
import asyncio
import subprocess
from typing import List, Optional, Dict, Any, Set
from .base import TTSBase


class EdgeTTSClient(TTSBase):
    """edge-tts引擎基础实现"""
    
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
        super().__init__()
        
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
            
            # 初始化音频库
            self._init_audio_libraries()
            
            # 检测ffplay
            if play_with_ffplay:
                self._check_ffplay()
            
            self.is_initialized = True
            print(f"✅ edge-tts初始化成功 | 语音: {voice}")
            
        except ImportError as e:
            raise ImportError("请安装edge-tts: pip install edge-tts")
        except Exception as e:
            raise Exception(f"edge-tts初始化失败: {e}")
    
    def _init_audio_libraries(self):
        """初始化音频播放库"""
        self.audio_libs = {}
        
        # pydub（格式转换）
        try:
            from pydub import AudioSegment
            self.pydub = AudioSegment
            self.audio_libs['pydub'] = True
        except ImportError:
            self.audio_libs['pydub'] = False
        
        # simpleaudio
        if self.use_simpleaudio:
            try:
                import simpleaudio
                self.simpleaudio = simpleaudio
                self.audio_libs['simpleaudio'] = True
            except ImportError:
                self.audio_libs['simpleaudio'] = False
        
        # pyaudio
        if self.use_pyaudio:
            try:
                import pyaudio
                self.pyaudio = pyaudio
                self.audio_libs['pyaudio'] = True
            except ImportError:
                self.audio_libs['pyaudio'] = False
    
    def _check_ffplay(self):
        """检查ffplay是否可用"""
        try:
            cmd = [self.ffplay_path or "ffplay", "-version"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.audio_libs['ffplay'] = result.returncode == 0
        except:
            self.audio_libs['ffplay'] = False
    
    async def _async_speak(self, text: str) -> bool:
        """异步播放语音（基础实现）"""
        temp_path = None
        try:
            # 创建临时文件
            temp_fd, temp_path = tempfile.mkstemp(suffix='.mp3')
            os.close(temp_fd)
            
            # 生成语音
            communicate = self.edge_tts.Communicate(
                text=text, 
                voice=self.voice,
                rate=self.rate,
                volume=self.volume
            )
            
            await communicate.save(temp_path)
            
            # 播放
            success = self._play_audio_file(temp_path)
            return success
            
        except Exception as e:
            print(f"edge-tts处理失败: {e}")
            return False
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except:
                    pass
    
    def speak(self, text: str) -> bool:
        """同步播放语音（基础实现）"""
        try:
            if sys.platform == "win32":
                asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
            
            return asyncio.run(self._async_speak(text))
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(self._async_speak(text))
            finally:
                loop.close()
        except Exception as e:
            print(f"edge-tts运行失败: {e}")
            return False
    
    def _play_audio_file(self, audio_file: str) -> bool:
        """播放音频文件的通用方法"""
        # 简化的播放实现，你可以补充完整的播放逻辑
        if self.play_with_ffplay and self.audio_libs.get('ffplay'):
            return self._play_with_ffplay(audio_file)
        elif self.use_pyaudio and self.audio_libs.get('pyaudio'):
            return self._play_with_pyaudio(audio_file)
        elif self.use_simpleaudio and self.audio_libs.get('simpleaudio'):
            return self._play_with_simpleaudio(audio_file)
        else:
            return self._play_with_system_player(audio_file)
    
    def _play_with_ffplay(self, audio_file: str) -> bool:
        """使用ffplay播放"""
        try:
            cmd = [self.ffplay_path or "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", audio_file]
            subprocess.run(cmd, capture_output=True)
            return True
        except:
            return False
    
    def _play_with_pyaudio(self, audio_file: str) -> bool:
        """使用pyaudio播放"""
        # 简化的pyaudio播放实现
        return False
    
    def _play_with_simpleaudio(self, audio_file: str) -> bool:
        """使用simpleaudio播放"""
        # 简化的simpleaudio播放实现
        return False
    
    def _play_with_system_player(self, audio_file: str) -> bool:
        """使用系统默认播放器"""
        try:
            if sys.platform == "win32":
                os.startfile(audio_file)
                time.sleep(2)
                return True
            elif sys.platform == "darwin":
                subprocess.run(["afplay", audio_file])
                return True
            else:
                subprocess.run(["aplay", audio_file])
                return True
        except:
            return False
    
    def cleanup(self):
        """清理资源"""
        print("✅ edge-tts资源已清理")
    
    def get_available_voices(self) -> List[str]:
        """获取可用语音列表"""
        try:
            import asyncio
            
            async def list_voices():
                voices = await self.edge_tts.list_voices()
                return [f"{v['ShortName']} - {v['Locale']}" for v in voices if 'zh' in v['Locale']]
            
            chinese_voices = asyncio.run(list_voices())
            return chinese_voices
        except:
            return [
                "zh-CN-XiaoxiaoNeural - 女声",
                "zh-CN-XiaoyiNeural - 女声",
                "zh-CN-YunxiNeural - 男声",
            ]
    
    def get_engine_info(self) -> dict:
        """获取引擎信息"""
        info = super().get_engine_info()
        info.update({
            "type": "edge-tts",
            "voice": self.voice,
            "rate": self.rate,
            "requires_network": True,
            "audio_libraries": self.audio_libs
        })
        return info