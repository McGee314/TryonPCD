#!/usr/bin/env python3
"""
Setup script to create default anime eye assets and verify installation
"""
import cv2
import numpy as np
from pathlib import Path


def create_anime_eye_assets():
    """Create default anime eye PNG assets with alpha channel"""
    print("Creating anime eye assets...")
    
    assets_dir = Path('assets')
    assets_dir.mkdir(exist_ok=True)
    
    # Create left anime eye
    size = 300
    left_eye = np.zeros((size, size, 4), dtype=np.uint8)
    
    center = (size // 2, size // 2)
    
    # White sclera (outer white part)
    cv2.ellipse(left_eye, center, (size//2 - 15, size//2 - 15), 
               0, 0, 360, (255, 255, 255, 255), -1)
    
    # Black outline
    cv2.ellipse(left_eye, center, (size//2 - 10, size//2 - 10), 
               0, 0, 360, (0, 0, 0, 255), 5)
    
    # Colored iris (anime-style purple/pink)
    cv2.ellipse(left_eye, center, (size//3 + 10, size//3 + 10), 
               0, 0, 360, (200, 120, 180, 255), -1)
    
    # Inner iris gradient effect
    cv2.ellipse(left_eye, center, (size//3, size//3), 
               0, 0, 360, (180, 100, 200, 255), -1)
    
    # Black pupil
    cv2.circle(left_eye, center, size//6, (20, 20, 40, 255), -1)
    
    # Large highlight (anime style)
    highlight1_pos = (center[0] - size//6, center[1] - size//6)
    cv2.circle(left_eye, highlight1_pos, size//8, (255, 255, 255, 230), -1)
    
    # Small highlight
    highlight2_pos = (center[0] + size//8, center[1] - size//10)
    cv2.circle(left_eye, highlight2_pos, size//15, (255, 255, 255, 200), -1)
    
    # Add sparkle effect
    sparkle_pos = (center[0] - size//4, center[1] + size//5)
    cv2.circle(left_eye, sparkle_pos, size//20, (255, 255, 255, 180), -1)
    
    # Save left eye
    left_path = assets_dir / 'anime_eye_left.png'
    cv2.imwrite(str(left_path), left_eye)
    print(f"✓ Created: {left_path}")
    
    # Create right eye (mirror of left)
    right_eye = cv2.flip(left_eye, 1)
    right_path = assets_dir / 'anime_eye_right.png'
    cv2.imwrite(str(right_path), right_eye)
    print(f"✓ Created: {right_path}")
    
    return True


def verify_installation():
    """Verify that all required packages are installed"""
    print("\n" + "="*60)
    print("Verifying Installation")
    print("="*60)
    
    packages = {
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'skimage': 'scikit-image',
        'joblib': 'joblib',
        'matplotlib': 'matplotlib',
    }
    
    all_ok = True
    for module, package in packages.items():
        try:
            __import__(module)
            print(f"✓ {package:<20} installed")
        except ImportError:
            print(f"✗ {package:<20} NOT FOUND")
            all_ok = False
    
    print("="*60)
    
    if all_ok:
        print("✓ All dependencies installed successfully!")
    else:
        print("✗ Some dependencies are missing. Run: pip install -r requirements.txt")
    
    return all_ok


def test_haar_cascades():
    """Test if Haar Cascades can be loaded"""
    print("\n" + "="*60)
    print("Testing Haar Cascades")
    print("="*60)
    
    try:
        face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        
        face_cascade = cv2.CascadeClassifier(face_cascade_path)
        eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        if not face_cascade.empty() and not eye_cascade.empty():
            print(f"✓ Face cascade loaded: {face_cascade_path}")
            print(f"✓ Eye cascade loaded: {eye_cascade_path}")
            print("="*60)
            return True
        else:
            print("✗ Failed to load Haar Cascades")
            print("="*60)
            return False
    except Exception as e:
        print(f"✗ Error loading cascades: {e}")
        print("="*60)
        return False


def create_directory_structure():
    """Create necessary directories"""
    print("\n" + "="*60)
    print("Creating Directory Structure")
    print("="*60)
    
    directories = [
        'assets',
        'assets/cascades',
        'models',
        'outputs',
        'pipelines'
    ]
    
    for directory in directories:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created/verified: {directory}/")
    
    print("="*60)


def main():
    print("\n" + "🎯 " + "="*58)
    print("   PCD-Tryon Setup - Anime Eye Try-On System")
    print("="*60 + "\n")
    
    # Create directories
    create_directory_structure()
    
    # Verify installation
    if not verify_installation():
        print("\n⚠️  Please install missing dependencies first:")
        print("   pip install -r requirements.txt")
        return
    
    # Test Haar Cascades
    if not test_haar_cascades():
        print("\n⚠️  Haar Cascade files not found!")
        return
    
    # Create anime eye assets
    print("\n" + "="*60)
    print("Creating Anime Eye Assets")
    print("="*60)
    create_anime_eye_assets()
    print("="*60)
    
    # Success message
    print("\n" + "✅ " + "="*58)
    print("   Setup Complete!")
    print("="*60)
    print("\nYou can now:")
    print("  1. Run on image:  python app.py infer --image your_image.jpg --mode haar")
    print("  2. Run webcam:    python app.py webcam --mode haar")
    print("  3. Train HOG+SVM: python app.py train --pos_dir data/faces --neg_dir data/non_faces")
    print("\nFor more options, run: python app.py --help")
    print()


if __name__ == '__main__':
    main()
