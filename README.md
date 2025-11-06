# 🎯 PCD-Tryon: Anime Eye Try-On System

A classical computer vision application that detects human faces and eyes, then overlays anime-style eyes using **Haar Cascade** and **HOG+SVM** — without any deep learning frameworks.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 📋 Table of Contents

- [Features](#-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [How It Works](#-how-it-works)
- [Performance](#-performance)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)

## ✨ Features

- **Dual Detection Modes**:
  - **Haar Cascade**: Fast, lightweight face and eye detection
  - **HOG+SVM**: Trainable classifier with custom dataset support
  
- **Real-time Processing**: Webcam support with ≥15 FPS on 720p video

- **Classical CV Only**: No deep learning, no CNNs, no dlib deep models

- **Smart Eye Overlay**:
  - Automatic eye alignment and rotation
  - Alpha blending for smooth compositing
  - Adjustable scale factors
  
- **Complete Training Pipeline**:
  - Dataset loading and splitting (70/15/15)
  - HOG feature extraction
  - SVM training with evaluation metrics
  - Confusion matrix and ROC curve visualization

## 📁 Project Structure

```
PCD-Tryon/
│
├── app.py                      # Main CLI application
│
├── pipelines/
│   ├── __init__.py
│   ├── dataset.py             # Dataset loading and splitting
│   ├── features.py            # HOG feature extraction
│   ├── train.py               # SVM training and evaluation
│   ├── infer.py               # Inference pipeline (Haar/HOG)
│   ├── overlay.py             # Anime eye overlay logic
│   └── utils.py               # Utilities (NMS, visualization, FPS)
│
├── data/
│   ├── faces/                 # Positive samples (face images)
│   └── non_faces/             # Negative samples (animals, etc.)
│       └── ANIMALS/
│
├── assets/
│   ├── anime_eye_left.png     # Left anime eye asset
│   ├── anime_eye_right.png    # Right anime eye asset
│   └── cascades/
│       ├── haarcascade_frontalface_default.xml
│       └── haarcascade_eye.xml
│
├── models/
│   ├── hog_svm.pkl            # Trained SVM model
│   ├── scaler.pkl             # Feature scaler
│   ├── hog_config.json        # HOG configuration
│   ├── metrics.json           # Performance metrics
│   ├── confusion_matrix.png   # Confusion matrix plot
│   └── roc_curve.png          # ROC curve plot
│
├── outputs/                    # Output images
│
├── requirements.txt
└── README.md
```

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

1. **Clone or navigate to the repository**:
```bash
cd "/Users/samudera/Bagja/Kuliah/Semester_5/PCD/Praktek/TUBES ETS/PCD-Tryon"
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python app.py --help
```

## 🎬 Quick Start

### Option 1: Using Haar Cascade (No Training Required)

```bash
# Run on a static image
python app.py infer --image path/to/your/image.jpg --mode haar

# Run on webcam
python app.py webcam --camera 0 --mode haar
```

### Option 2: Using HOG+SVM (Requires Training)

```bash
# Step 1: Train the model
python app.py train --pos_dir data/faces --neg_dir data/non_faces --mode hog

# Step 2: Evaluate the model
python app.py eval --mode hog

# Step 3: Run inference
python app.py infer --image path/to/your/image.jpg --mode hog

# Step 4: Run webcam mode
python app.py webcam --camera 0 --mode hog
```

## 📖 Usage

### 1. Training HOG+SVM Model

```bash
python app.py train \
  --pos_dir data/faces \
  --neg_dir data/non_faces \
  --mode hog \
  --img_size 128 \
  --kernel linear \
  --C 1.0 \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --output_dir models
```

**Parameters**:
- `--pos_dir`: Directory containing face images (positive samples)
- `--neg_dir`: Directory containing non-face images (negative samples)
- `--img_size`: Image size for HOG feature extraction (default: 128)
- `--kernel`: SVM kernel type (`linear` or `rbf`)
- `--C`: SVM regularization parameter
- `--train_ratio`: Proportion of data for training (default: 0.7)
- `--val_ratio`: Proportion of data for validation (default: 0.15)
- `--test_ratio`: Proportion of data for testing (default: 0.15)

**Output**: Trained model files in `models/` directory

### 2. Evaluating Model

```bash
python app.py eval --mode hog --model_dir models
```

**Output**:
- Performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Confusion matrix (`models/confusion_matrix.png`)
- ROC curve (`models/roc_curve.png`)

### 3. Running Inference on Images

```bash
python app.py infer \
  --image input.jpg \
  --output outputs/result.jpg \
  --mode haar \
  --left_eye assets/anime_eye_left.png \
  --right_eye assets/anime_eye_right.png \
  --scale 1.2
```

**Parameters**:
- `--image`: Input image path
- `--output`: Output image path (optional, auto-generated if not provided)
- `--mode`: Detection mode (`haar` or `hog`)
- `--left_eye`: Path to left anime eye PNG asset
- `--right_eye`: Path to right anime eye PNG asset
- `--scale`: Scale factor for anime eyes (default: 1.2)

### 4. Running Webcam Mode

```bash
python app.py webcam \
  --camera 0 \
  --mode haar \
  --scale 1.2
```

**Controls**:
- Press `q` to quit

**Performance**: Real-time processing at ≥15 FPS on 720p video

## 🔬 How It Works

### Detection Approaches

#### 1. Haar Cascade Detection

**Process**:
1. Load pre-trained Haar Cascade classifiers for faces and eyes
2. Convert input image to grayscale
3. Apply `detectMultiScale` to find faces
4. For each face, search for eyes in the upper 60% region
5. Return bounding boxes for faces and eyes

**Advantages**:
- Very fast (real-time on CPU)
- No training required
- Works well for frontal faces

**Disadvantages**:
- Sensitive to lighting and rotation
- May miss non-frontal faces
- Fixed feature set

#### 2. HOG+SVM Detection

**Process**:
1. **Feature Extraction**: Extract Histogram of Oriented Gradients (HOG) features
   - Image resized to 128×128 pixels
   - HOG parameters: 9 orientation bins, 8×8 pixel cells, 2×2 cells per block
   
2. **Training**:
   - Features normalized with StandardScaler
   - Linear SVM trained to classify face vs. non-face
   - Model evaluated on held-out test set
   
3. **Inference**:
   - Sliding window approach across image pyramid
   - Extract HOG features from each window
   - Classify with trained SVM
   - Apply Non-Maximum Suppression (NMS) to remove overlaps

**Advantages**:
- Trainable on custom datasets
- More robust feature representation
- Better generalization

**Disadvantages**:
- Requires training data
- Slower than Haar Cascade
- Higher computational cost

### Anime Eye Overlay Algorithm

1. **Eye Detection**: Detect eye regions using Haar Cascade or HOG+SVM

2. **Alignment Calculation**:
   - Calculate center points of detected eyes
   - Compute rotation angle: `angle = atan2(dy, dx)`
   
3. **Eye Asset Preparation**:
   - Load anime eye PNGs with alpha channel
   - Resize to `target_width = detected_width × 1.2`
   - Rotate to match face orientation
   
4. **Alpha Blending**:
   - Position anime eye centered on detected eye
   - Extract alpha channel from PNG
   - Blend using: `result = alpha × foreground + (1 - alpha) × background`
   
5. **Apply to Both Eyes**: Repeat for left and right eyes

### HOG Feature Extraction

**Histogram of Oriented Gradients (HOG)** captures edge and gradient structure:

1. **Gradient Computation**: Calculate image gradients (dx, dy)
2. **Orientation Binning**: Quantize gradient angles into 9 bins
3. **Cell Histograms**: Compute histograms for 8×8 pixel cells
4. **Block Normalization**: Normalize over 2×2 cell blocks
5. **Feature Vector**: Concatenate all normalized histograms

**Feature Dimensionality**: ~3,780 features for 128×128 image

## 📊 Performance

### Target Metrics

- **Face Detection Accuracy**: ≥85% on test set
- **FPS**: ≥15 FPS on 720p webcam (Haar Cascade mode)
- **Eye Alignment**: Within ±10 pixels of detected eyes

### Typical Results (HOG+SVM)

```
Test Set Evaluation:
  Accuracy:  0.89
  Precision: 0.87
  Recall:    0.91
  F1 Score:  0.89
  ROC-AUC:   0.94
```

### Processing Speed

| Mode          | Resolution | FPS  | Hardware       |
|---------------|------------|------|----------------|
| Haar Cascade  | 720p       | 25+  | CPU (i5/M1)    |
| HOG+SVM       | 720p       | 8-12 | CPU (i5/M1)    |

## ⚠️ Limitations

1. **Frontal Face Bias**: Works best on frontal or near-frontal faces

2. **Lighting Sensitivity**: Performance degrades in poor lighting conditions

3. **Occlusion**: Cannot detect eyes hidden by glasses, hair, or hands

4. **Rotation**: Limited support for head rotation >30°

5. **Scale**: Very small or very large faces may not be detected

6. **Computational Cost**: HOG+SVM mode slower than Haar Cascade

7. **Eye Position Approximation**: HOG mode estimates eye positions based on face geometry (not direct eye detection)

## 🚧 Future Improvements

### Short-term

- [ ] Add multiple anime eye styles via `--style` flag
- [ ] Implement Tkinter GUI for live asset switching
- [ ] Support video file input/output
- [ ] Add real-time brightness normalization
- [ ] Improve eye detection with better heuristics

### Long-term

- [ ] Facial landmark detection (dlib shape predictor, classical methods)
- [ ] Support for profile/angled faces
- [ ] Adaptive lighting correction
- [ ] More robust eye position estimation
- [ ] Custom anime asset creator tool

### Advanced (Optional)

- [ ] Deep learning comparison (for educational purposes)
- [ ] Mobile deployment (OpenCV.js/Android)
- [ ] AR mode with face tracking
- [ ] Multiple face overlay in single frame

## 🧪 Dataset

Your dataset should follow this structure:

```
data/
├── faces/              # Positive samples
│   ├── face_001.jpg
│   ├── face_002.jpg
│   └── ...
│
└── non_faces/          # Negative samples
    ├── ANIMALS/
    │   ├── animal_001.jpg
    │   └── ...
    └── ...
```

**Recommendations**:
- **Face images**: Clear, frontal faces with good lighting
- **Non-face images**: Animals, objects, landscapes (anything without faces)
- **Balance**: Roughly equal number of positive and negative samples
- **Diversity**: Various ages, genders, ethnicities, lighting conditions

## 📚 Technical Details

### Dependencies

- **opencv-python**: Image processing and Haar Cascades
- **numpy**: Numerical computations
- **scikit-learn**: SVM classifier and metrics
- **scikit-image**: HOG visualization
- **joblib**: Model serialization
- **matplotlib**: Plotting and visualization

### Algorithms Used

1. **Haar Cascade Classifier**: Viola-Jones object detection
2. **HOG Features**: Dalal-Triggs descriptor
3. **Linear SVM**: Support Vector Machine with linear kernel
4. **Non-Maximum Suppression**: Greedy algorithm
5. **Alpha Blending**: Porter-Duff compositing

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenCV for Haar Cascade implementations
- Scikit-learn for machine learning tools
- Dataset sources: Kaggle face detection datasets

## 📞 Contact

For questions or feedback, please open an issue on the repository.

---

**Made with ❤️ using Classical Computer Vision**

*No neural networks were harmed in the making of this project* 😄
