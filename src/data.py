import torch
from tokenizer import tokenizer
from config import FairyTaleConfig

cfg = FairyTaleConfig()

def load_data():
    try:
        with open("input.txt", "r", encoding="utf-8") as f:
            raw_text = f.read()
    except FileNotFoundError:
        raw_text = "Hello world. This is a fake fairy tale test."
    data = tokenizer.encode(raw_text)
    n = int(0.9 * len(data))
    return data[:n], data[n:]

train_ids, val_ids = load_data()

def get_batch(split, batch_size=32):
    ids = train_ids if split == 'train' else val_ids
    ix = torch.randint(len(ids) - cfg.block_size - 1, (batch_size,))
    x = torch.stack([torch.tensor(ids[i:i+cfg.block_size]) for i in ix])
    y = torch.stack([torch.tensor(ids[i+1:i+1+cfg.block_size]) for i in ix])
    return x.to(cfg.device), y.to(cfg.device)