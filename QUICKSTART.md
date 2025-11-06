# 🚀 Quick Start Guide

## Installation (5 minutes)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run Setup

```bash
python setup.py
```

This will:
- ✓ Verify all dependencies are installed
- ✓ Create anime eye assets
- ✓ Set up directory structure
- ✓ Test Haar Cascade files

## Usage

### 🎯 Quick Demo (No Training Required)

**Test on an image:**
```bash
python app.py infer --image path/to/your/photo.jpg --mode haar
```

**Try webcam mode:**
```bash
python app.py webcam --mode haar
```

Press `q` to quit webcam mode.

### 🎓 Train Your Own Model (Optional)

**Step 1: Train HOG+SVM**
```bash
python app.py train --pos_dir data/faces --neg_dir data/non_faces --mode hog
```

Training takes ~2 minutes on typical hardware.

**Step 2: Evaluate**
```bash
python app.py eval --mode hog
```

**Step 3: Use trained model**
```bash
python app.py infer --image your_image.jpg --mode hog
python app.py webcam --mode hog
```

## Examples

### Basic Usage

```bash
# Process single image with Haar Cascade
python app.py infer --image selfie.jpg --mode haar

# Process with custom output path
python app.py infer --image selfie.jpg --output result.jpg --mode haar

# Adjust anime eye size
python app.py infer --image selfie.jpg --scale 1.5 --mode haar
```

### Advanced Usage

```bash
# Train with custom parameters
python app.py train \
  --pos_dir data/faces \
  --neg_dir data/non_faces \
  --img_size 64 \
  --kernel rbf \
  --C 10.0

# Use custom anime eye assets
python app.py infer \
  --image photo.jpg \
  --left_eye custom_left.png \
  --right_eye custom_right.png \
  --mode haar
```

## Troubleshooting

### Issue: "Module not found"
**Solution:** Run `pip install -r requirements.txt`

### Issue: "Failed to load image"
**Solution:** Check that the image path is correct and the file exists

### Issue: "No faces detected"
**Solution:** 
- Ensure the image has clear, frontal faces
- Try adjusting lighting
- Use a different image with better face visibility

### Issue: "Low FPS in webcam mode"
**Solution:**
- Use `--mode haar` (faster than HOG)
- Close other applications
- Reduce video resolution in camera settings

### Issue: "HOG model not found"
**Solution:** Train the model first: `python app.py train --mode hog`

## Performance Tips

1. **For speed**: Use `--mode haar`
2. **For accuracy**: Train and use `--mode hog`
3. **For large images**: Images are auto-resized to reasonable dimensions
4. **For webcam**: Haar mode achieves 25+ FPS, HOG mode ~10 FPS

## Dataset Preparation

If you want to train your own model with different data:

1. **Collect face images** → Place in `data/faces/`
2. **Collect non-face images** → Place in `data/non_faces/`
3. **Recommended**:
   - At least 500 samples per class
   - Diverse lighting, angles, ages
   - Roughly equal positive/negative samples

## Next Steps

- Experiment with different `--scale` values (0.8 to 2.0)
- Try different anime eye assets
- Train with your own dataset
- Read the full README.md for detailed documentation

## Help

Run any command with `--help` for detailed options:

```bash
python app.py --help
python app.py train --help
python app.py infer --help
python app.py webcam --help
```

---

**Happy Try-On! 🎨✨**
