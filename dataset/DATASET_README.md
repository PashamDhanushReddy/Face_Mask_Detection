# Dataset Setup Instructions

## Dataset: Face Mask Lite Dataset (Kaggle)
- **Link**: https://www.kaggle.com/datasets/chandrikadeb7/face-mask-lite-dataset
- **Size**: ~3800 images
- **Classes**: `with_mask` / `without_mask`

---

## Steps to Download

### Option 1: Manual Download (Recommended for beginners)
1. Go to: https://www.kaggle.com/datasets/chandrikadeb7/face-mask-lite-dataset
2. Click **Download** (requires free Kaggle account)
3. Extract the ZIP file
4. Copy the folders:
   - `with_mask/` → place inside `dataset/with_mask/`
   - `without_mask/` → place inside `dataset/without_mask/`

### Option 2: Kaggle API (Command Line)
```bash
pip install kaggle
kaggle datasets download -d chandrikadeb7/face-mask-lite-dataset
unzip face-mask-lite-dataset.zip -d dataset/
```

> Make sure your `~/.kaggle/kaggle.json` API key is set up first.

---

## Expected Directory Structure After Download

```
dataset/
├── with_mask/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── without_mask/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

> The notebook auto-splits data into 80% train / 20% validation. No manual splitting needed!
