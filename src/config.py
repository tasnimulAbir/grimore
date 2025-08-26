import torch

class FairyTaleConfig:
    vocab_size = 256           # byte tokenizer → 256 tokens
    block_size = 256           # max context length
    n_layer = 6                # transformer blocks
    n_head  = 8                 # attention heads
    n_embd  = 512               # embedding dimension
    dropout = 0.1               # dropout rate
    device  = 'cuda' if torch.cuda.is_available() else 'cpu'