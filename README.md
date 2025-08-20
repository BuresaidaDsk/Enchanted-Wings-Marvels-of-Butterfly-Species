# Enchanted Wings: Marvels of Butterfly Species 🦋

A complete project for butterfly image classification with transfer learning (PyTorch).
Includes training, evaluation (accuracy/F1/confusion matrix), Grad-CAM explainability,
and a Streamlit demo for citizen science & education.

## Project Structure
```
enchanted-wings/
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ train/ (75 class folders)
│  ├─ val/   (75 class folders)
│  └─ test/  (75 class folders)
├─ src/
│  ├─ config.py
│  ├─ dataset.py
│  ├─ transforms.py
│  ├─ model.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ infer.py
│  ├─ gradcam.py
│  └─ utils.py
├─ app/
│  └─ streamlit_app.py
└─ scripts/
   └─ verify_dataset.py
```

## Quickstart
```bash
pip install -r requirements.txt
# Place your dataset into data/train, data/val, data/test (each with 75 class folders)
python -m scripts.verify_dataset
python -m src.train
python -m src.evaluate outputs/checkpoints/best.ckpt
python -m src.infer /path/to/image.jpg
streamlit run app/streamlit_app.py
```
