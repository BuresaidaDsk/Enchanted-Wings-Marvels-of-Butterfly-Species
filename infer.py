from pathlib import Path
import torch
import cv2
import numpy as np
from .config import Config
from .model import build_model
from .transforms import get_transforms

def load_model(ckpt_path: str):
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, val_tfms = get_transforms(cfg.image_size)

    state = torch.load(ckpt_path, map_location='cpu')
    class_names = state['class_names']
    model = build_model(num_classes=len(class_names), dropout=cfg.dropout, pretrained=False)
    model.load_state_dict(state['model_state'])
    model.to(device).eval()
    return model, class_names, device, val_tfms

def predict(image_path: str, ckpt_path: str, topk: int = 5):
    model, class_names, device, val_tfms = load_model(ckpt_path)

    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    transformed = val_tfms(image=img_rgb)
    x = transformed['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        topk_probs, topk_idx = probs.topk(topk, dim=1)

    results = [(class_names[i], float(p)) for i, p in zip(topk_idx[0].cpu().tolist(), topk_probs[0].cpu().tolist())]
    return results

if __name__ == '__main__':
    import sys
    img = sys.argv[1]
    print(predict(img, 'outputs/checkpoints/best.ckpt'))
