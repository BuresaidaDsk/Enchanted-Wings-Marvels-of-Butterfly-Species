import streamlit as st
import torch
from PIL import Image
import numpy as np
from pathlib import Path
import sys
sys.path.append('src')
from config import Config
from model import build_model
from transforms import get_transforms
from gradcam import GradCAM, overlay_cam

st.set_page_config(page_title='Enchanted Wings — Butterfly ID', layout='centered')
st.title('🦋 Enchanted Wings — Butterfly Species Identifier')

ckpt_path = st.text_input('Checkpoint path', 'outputs/checkpoints/best.ckpt')

uploaded = st.file_uploader('Upload a butterfly image', type=['jpg','jpeg','png'])

if uploaded and Path(ckpt_path).exists():
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, val_tfms = get_transforms(cfg.image_size)

    state = torch.load(ckpt_path, map_location='cpu')
    class_names = state['class_names']
    model = build_model(num_classes=len(class_names), dropout=cfg.dropout, pretrained=False)
    model.load_state_dict(state['model_state'])
    model.to(device).eval()

    pil = Image.open(uploaded).convert('RGB')
    img_rgb = np.array(pil)
    tfm = val_tfms(image=img_rgb)
    x = tfm['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        topk = probs.argsort()[-5:][::-1]

    st.subheader('Top‑5 Predictions')
    for i in topk:
        st.write(f"{class_names[i]} — {probs[i]:.2%}")

    # GradCAM visualization
    cam_gen = GradCAM(model)
    cam = cam_gen(x)
    cam_img = overlay_cam(img_rgb, cam)
    st.image([pil, Image.fromarray(cam_img)], caption=['Original', 'Grad‑CAM focus'], width=320)
else:
    st.info('Upload an image and make sure checkpoint exists.')
