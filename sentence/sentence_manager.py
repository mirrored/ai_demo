# sentence_manager.py
import threading
import queue
import time
from typing import Optional, List


class SentenceManager:
    def __init__(self):
        self.sentences = []
        self.lock = threading.Lock()  # 用于线程安全的锁
        self.new_sentence_event = threading.Event()  # 新句子到达的事件
        self.sentence_queue = queue.Queue()  # 用于实时获取句子的队列
        self.current_index = 0  # 新增：用于按顺序获取句子的索引
    
    def add(self, sentence: str):
        """添加句子（线程安全）"""
        sentence = sentence.strip()
        if sentence:
            with self.lock:
                self.sentences.append(sentence)
                self.sentence_queue.put(sentence)  # 放入队列
            self.new_sentence_event.set()  # 触发新句子事件
            time.sleep(0.01)  # 短暂延迟确保事件被处理
            self.new_sentence_event.clear()
    
    def get_all(self) -> List[str]:
        """获取所有句子（线程安全）"""
        with self.lock:
            return list(self.sentences)
    
    def get_next_sentence(self, timeout: float = None) -> Optional[str]:
        """
        获取下一个新句子（阻塞直到有新句子或超时）
        
        Args:
            timeout: 超时时间（秒），None表示无限等待
            
        Returns:
            如果有新句子则返回句子，超时返回None
        """
        try:
            return self.sentence_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_next_in_order(self) -> Optional[str]:
        """
        按顺序获取下一个句子（不阻塞）
        
        Returns:
            如果有未获取的句子则返回，否则返回None
        """
        with self.lock:
            if self.current_index < len(self.sentences):
                sentence = self.sentences[self.current_index]
                self.current_index += 1
                return sentence
            return None
    
    def has_more_sentences(self) -> bool:
        """
        检查是否还有未按顺序获取的句子
        
        Returns:
            True: 还有未获取的句子
            False: 所有句子都已获取
        """
        with self.lock:
            return self.current_index < len(self.sentences)
    
    def wait_for_new_sentence(self, timeout: float = None) -> bool:
        """
        等待新句子到达
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            True: 有新句子到达
            False: 超时
        """
        return self.new_sentence_event.wait(timeout)
    
    def clear(self):
        """清空所有句子和队列（线程安全）"""
        with self.lock:
            self.sentences.clear()
            self.current_index = 0  # 重置索引
            # 清空队列
            while not self.sentence_queue.empty():
                try:
                    self.sentence_queue.get_nowait()
                except queue.Empty:
                    break
            self.new_sentence_event.clear()
    
    def has_new_sentence(self) -> bool:
        """检查是否有新句子"""
        return not self.sentence_queue.empty()
    
    def reset_index(self):
        """重置顺序索引到开头"""
        with self.lock:
            self.current_index = 0