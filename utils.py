import random, numpy as np, torch
from pathlib import Path

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def save_checkpoint(state: dict, out_path: Path, is_best: bool = False):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_path)
    if is_best:
        best_path = out_path.with_name('best.ckpt')
        torch.save(state, best_path)

def accuracy(output, target):
    with torch.no_grad():
        preds = output.argmax(dim=1)
        return (preds == target).float().mean().item()
