class SentenceManager:
    def __init__(self):
        self.sentences = []

    def add(self, sentence: str):
        sentence = sentence.strip()
        if sentence:
            self.sentences.append(sentence)

    def get_all(self):
        return list(self.sentences)

    def clear(self):
        self.sentences.clear()
