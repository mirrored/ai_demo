# install_tts.py
import subprocess
import sys
import os

def check_and_install():
    """检查和安装必要依赖"""
    
    print("检查TTS系统依赖...")
    print("=" * 60)
    
    # 基本依赖
    basic_packages = [
        "pyttsx3>=2.90",
        "edge-tts>=6.1.3",
        "pydub>=0.25.1",  # 用于音频格式转换
    ]
    
    # 音频播放库
    audio_packages = [
        "simpleaudio>=1.0.4",
        "pyaudio>=0.2.11",
    ]
    
    # 安装基本包
    print("\n安装基本包...")
    for package in basic_packages:
        print(f"安装 {package}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"  ✓ 成功")
        except:
            print(f"  ✗ 失败")
    
    # 询问是否安装音频播放库
    print("\n音频播放库（可选）:")
    print("1. simpleaudio - 跨平台WAV播放")
    print("2. pyaudio - 高级音频处理")
    
    choice = input("\n选择要安装的库 (输入数字，多个用逗号分隔，如'1,2'): ")
    
    if '1' in choice:
        print("安装 simpleaudio...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "simpleaudio"])
            print("  ✓ 成功")
        except:
            print("  ✗ 失败")
    
    if '2' in choice:
        print("安装 pyaudio...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pyaudio"])
            print("  ✓ 成功")
        except:
            print("  ✗ 失败，可能需要额外依赖")
            if sys.platform == "win32":
                print("在Windows上，可以尝试从 https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio 下载")
    
    # 检查ffmpeg
    print("\n检查ffmpeg/ffplay...")
    try:
        result = subprocess.run(["ffplay", "-version"], 
                              stdout=subprocess.PIPE, 
                              stderr=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        if result.returncode == 0:
            print("✓ ffplay已安装")
        else:
            print("✗ ffplay未找到")
            print("\nffmpeg安装指引:")
            if sys.platform == "win32":
                print("1. 下载: https://github.com/BtbN/FFmpeg-Builds/releases")
                print("2. 下载 'ffmpeg-master-latest-win64-gpl.zip'")
                print("3. 解压，将bin目录添加到PATH")
            elif sys.platform == "darwin":
                print("运行: brew install ffmpeg")
            else:
                print("运行: sudo apt-get install ffmpeg")
    except FileNotFoundError:
        print("✗ ffplay未找到")
    
    print("\n" + "=" * 60)
    print("安装完成！")
    print("\n使用建议:")
    print("1. 离线使用: TTSManager(provider='pyttsx3')")
    print("2. 在线高质量: TTSManager(provider='edge-tts', play_with_ffplay=True)")
    print("3. 纯Python: TTSManager(provider='edge-tts', use_pyaudio=True)")

if __name__ == "__main__":
    check_and_install()