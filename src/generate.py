import torch
import textwrap
import random
from rich.console import Console
from contextlib import nullcontext
from config import FairyTaleConfig
from model import MiniTale
from tokenizer import tokenizer

console = Console()

cfg = FairyTaleConfig()
model = MiniTale(cfg).to(cfg.device)
model.load_state_dict(torch.load("mini_tale.pth", map_location=cfg.device))
model.eval()

# no grad/context manager for generation speed and stability
ctx = torch.no_grad()

def pretty_print(text: str, color: str):
    paragraphs = text.split("\n\n")
    for paragraph in paragraphs:
        wrapped_para = textwrap.fill(paragraph.strip(), width=80)
        if wrapped_para:
            console.print(wrapped_para, style=color)
            print()

prompt = input("Enter initial prompt: ")
# Normalize prompt and make sure it ends with a space or punctuation so the model continues smoothly
if prompt and prompt[-1] not in ".!?\n\t ":
    prompt = prompt + ": "

idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(cfg.device)
first_run = True  # so we show the prompt on the first print

while True:
    with ctx:
        out = model.generate(
            idx,
            max_new_tokens=240,      # smaller chunks -> fewer incoherent rambles
            # Tip: for stronger adherence to prompt, reduce temperature (e.g., 0.6) or add top_p=0.9 if supported
            temperature=0.7,         # cooler -> more coherent
            top_k=100                # a bit more diverse than 50
        )
    # Decode only the newly generated continuation for display
    new_tokens = out[0, -240:].cpu().numpy()
    continuation = tokenizer.decode(new_tokens)

    # Choose a single random color per iteration
    colors = ["red", "yellow", "green", "cyan", "blue", "magenta"]
    color = random.choice(colors)

    # Trim to the last full sentence to avoid mid-sentence cutoffs
    last_stop = max(continuation.rfind("."), continuation.rfind("!"), continuation.rfind("?"))
    segment = continuation[: last_stop + 1] if last_stop != -1 else continuation

    # On the first run, show the original prompt + the new segment so it's clear the prompt was used
    display_text = (prompt + segment) if first_run else segment
    pretty_print(display_text, color)
    first_run = False

    cont = input("Generate more? (y/n): ").strip().lower()
    if cont != "y":
        break

    # Continue generation from tokens directly (avoids decode/re-encode drift)
    # Keep a rolling window so context (including the original prompt) remains influential
    ctx_len = getattr(cfg, "block_size", 512)
    idx = out[:, -ctx_len:].to(cfg.device)