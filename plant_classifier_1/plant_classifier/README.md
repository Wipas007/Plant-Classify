# 🌿 Plant Classifier — MobileNetV2 Fine-Tuning

Classify your own plants using transfer learning on MobileNetV2.

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Organize your photos
```
raw_data/
  rose/         ← ~50–200 photos per class
  sunflower/
  fern/
  ...
```

### 3. Split into train / val
```bash
python utils/prepare_dataset.py --src raw_data --dst data --val_split 0.2
```

### 4. Train the model
```bash
python train.py
```
Training runs in two phases:
- **Phase 1** (10 epochs) — only the new classification head is trained
- **Phase 2** (20 epochs) — the last 30 MobileNetV2 layers are unfrozen and fine-tuned

The best model is saved to `models/plant_classifier.keras`.

### 5. Predict on new images
```bash
# Single image
python predict.py --image my_plant.jpg

# Whole folder
python predict.py --folder my_photos/
```

---

## Project structure
```
plant_classifier/
├── train.py                  ← training pipeline
├── predict.py                ← inference script
├── requirements.txt
├── utils/
│   └── prepare_dataset.py    ← train/val split helper
├── data/
│   ├── train/
│   └── val/
└── models/
    ├── plant_classifier.keras
    └── class_names.json
```

---

## Tips
- Aim for at least **50 images per class** (more = better)
- Photos should vary in angle, lighting, and background
- If accuracy is low, collect more data before increasing epochs
- Use Google Images or iNaturalist to build your dataset quickly
