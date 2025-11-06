#!/usr/bin/env python3
"""
Test script to verify the PCD-Tryon installation and basic functionality
"""
import sys
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("\n" + "="*60)
    print("Testing Package Imports")
    print("="*60)
    
    tests = []
    
    # Test OpenCV
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        tests.append(False)
    
    # Test NumPy
    try:
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        tests.append(False)
    
    # Test scikit-learn
    try:
        import sklearn
        print(f"✓ scikit-learn version: {sklearn.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
        tests.append(False)
    
    # Test scikit-image
    try:
        import skimage
        print(f"✓ scikit-image version: {skimage.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ scikit-image import failed: {e}")
        tests.append(False)
    
    # Test joblib
    try:
        import joblib
        print(f"✓ joblib version: {joblib.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ joblib import failed: {e}")
        tests.append(False)
    
    # Test matplotlib
    try:
        import matplotlib
        print(f"✓ matplotlib version: {matplotlib.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ matplotlib import failed: {e}")
        tests.append(False)
    
    print("="*60)
    return all(tests)


def test_pipeline_imports():
    """Test if pipeline modules can be imported"""
    print("\n" + "="*60)
    print("Testing Pipeline Modules")
    print("="*60)
    
    modules = [
        'pipelines.dataset',
        'pipelines.features',
        'pipelines.train',
        'pipelines.infer',
        'pipelines.overlay',
        'pipelines.utils'
    ]
    
    tests = []
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}")
            tests.append(True)
        except ImportError as e:
            print(f"✗ {module}: {e}")
            tests.append(False)
    
    print("="*60)
    return all(tests)


def test_file_structure():
    """Test if required files and directories exist"""
    print("\n" + "="*60)
    print("Testing File Structure")
    print("="*60)
    
    required_dirs = [
        'data/faces',
        'data/non_faces',
        'assets',
        'models',
        'outputs',
        'pipelines'
    ]
    
    required_files = [
        'app.py',
        'requirements.txt',
        'README.md',
        'pipelines/__init__.py',
        'pipelines/dataset.py',
        'pipelines/features.py',
        'pipelines/train.py',
        'pipelines/infer.py',
        'pipelines/overlay.py',
        'pipelines/utils.py'
    ]
    
    tests = []
    
    # Check directories
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists() and path.is_dir():
            print(f"✓ {dir_path}/")
            tests.append(True)
        else:
            print(f"✗ {dir_path}/ not found")
            tests.append(False)
    
    # Check files
    for file_path in required_files:
        path = Path(file_path)
        if path.exists() and path.is_file():
            print(f"✓ {file_path}")
            tests.append(True)
        else:
            print(f"✗ {file_path} not found")
            tests.append(False)
    
    print("="*60)
    return all(tests)


def test_haar_cascades():
    """Test if Haar Cascades are available"""
    print("\n" + "="*60)
    print("Testing Haar Cascade Classifiers")
    print("="*60)
    
    try:
        import cv2
        
        # Test face cascade
        face_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(face_path)
        
        if face_cascade.empty():
            print(f"✗ Face cascade failed to load")
            return False
        else:
            print(f"✓ Face cascade loaded")
        
        # Test eye cascade
        eye_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        eye_cascade = cv2.CascadeClassifier(eye_path)
        
        if eye_cascade.empty():
            print(f"✗ Eye cascade failed to load")
            return False
        else:
            print(f"✓ Eye cascade loaded")
        
        print("="*60)
        return True
        
    except Exception as e:
        print(f"✗ Error testing Haar Cascades: {e}")
        print("="*60)
        return False


def test_anime_eye_assets():
    """Test if anime eye assets exist or can be created"""
    print("\n" + "="*60)
    print("Testing Anime Eye Assets")
    print("="*60)
    
    left_eye = Path('assets/anime_eye_left.png')
    right_eye = Path('assets/anime_eye_right.png')
    
    tests = []
    
    if left_eye.exists():
        print(f"✓ Left anime eye found: {left_eye}")
        tests.append(True)
    else:
        print(f"⚠ Left anime eye not found: {left_eye}")
        print(f"  Run 'python setup.py' to create default assets")
        tests.append(False)
    
    if right_eye.exists():
        print(f"✓ Right anime eye found: {right_eye}")
        tests.append(True)
    else:
        print(f"⚠ Right anime eye not found: {right_eye}")
        print(f"  Run 'python setup.py' to create default assets")
        tests.append(False)
    
    print("="*60)
    return all(tests)


def test_dataset():
    """Test if dataset is available"""
    print("\n" + "="*60)
    print("Testing Dataset")
    print("="*60)
    
    faces_dir = Path('data/faces')
    non_faces_dir = Path('data/non_faces')
    
    # Count face images
    face_images = list(faces_dir.glob('*.jpg')) + list(faces_dir.glob('*.jpeg')) + list(faces_dir.glob('*.png'))
    print(f"✓ Found {len(face_images)} face images in {faces_dir}/")
    
    # Count non-face images (including subdirectories)
    non_face_images = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        non_face_images.extend(non_faces_dir.rglob(ext))
    print(f"✓ Found {len(non_face_images)} non-face images in {non_faces_dir}/")
    
    print("="*60)
    
    if len(face_images) < 10 or len(non_face_images) < 10:
        print("\n⚠ Note: Small dataset detected.")
        print("  For training HOG+SVM, at least 100 samples per class recommended.")
        return False
    
    return True


def main():
    print("\n" + "🎯 " + "="*58)
    print("   PCD-Tryon System Test")
    print("="*60)
    
    all_tests = []
    
    # Run all tests
    all_tests.append(test_imports())
    all_tests.append(test_pipeline_imports())
    all_tests.append(test_file_structure())
    all_tests.append(test_haar_cascades())
    all_tests.append(test_anime_eye_assets())
    all_tests.append(test_dataset())
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    if all(all_tests):
        print("✅ All critical tests passed!")
        print("\nYou can now:")
        print("  • Run inference: python app.py infer --image YOUR_IMAGE.jpg --mode haar")
        print("  • Run webcam:    python app.py webcam --mode haar")
        print("  • Train model:   python app.py train --pos_dir data/faces --neg_dir data/non_faces")
    else:
        print("⚠️  Some tests failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("  • Install dependencies: pip install -r requirements.txt")
        print("  • Run setup script:     python setup.py")
        print("  • Check file paths and directory structure")
        return 1
    
    print("="*60 + "\n")
    return 0


if __name__ == '__main__':
    sys.exit(main())
