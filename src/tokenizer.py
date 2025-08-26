class ByteTokenizer:
    def encode(self, text: str):
        return [b for b in text.encode('utf-8')]
    def decode(self, ids):
        ids = [max(0, min(255, int(i))) for i in ids]
        return bytes(ids).decode('utf-8', errors='ignore')

tokenizer = ByteTokenizer()