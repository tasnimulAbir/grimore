import torch
from config import FairyTaleConfig
from model import MiniTale
from data import get_batch
from tokenizer import tokenizer

cfg = FairyTaleConfig()
model = MiniTale(cfg).to(cfg.device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

max_iters = 2000
eval_interval = 200
batch_size = 32

def estimate_loss(iters=50):
    model.eval()
    out = {}
    with torch.no_grad():
        for split in ['train', 'val']:
            losses = []
            for _ in range(iters):
                xb, yb = get_batch(split, batch_size)
                _, loss = model(xb, yb)
                losses.append(loss.item())
            out[split] = sum(losses)/len(losses)
    model.train()
    return out

for step in range(1, max_iters+1):
    xb, yb = get_batch('train', batch_size)
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {step} | train {losses['train']:.3f} | val {losses['val']:.3f}")

# Save model
torch.save(model.state_dict(), "mini_tale.pth")