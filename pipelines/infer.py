"""
Inference pipeline for face and eye detection
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
from pipelines.utils import create_logger, non_max_suppression
from pipelines.features import HOGFeatureExtractor, SlidingWindowDetector
from pipelines.overlay import AnimeEyeOverlay

logger = create_logger(__name__)


class HaarCascadeDetector:
    """Face and eye detection using Haar Cascades"""
    
    def __init__(self, face_cascade_path: str = None, eye_cascade_path: str = None):
        """
        Initialize Haar Cascade detector
        
        Args:
            face_cascade_path: Path to face cascade XML
            eye_cascade_path: Path to eye cascade XML
        """
        # Default to OpenCV's built-in cascades if not provided
        if face_cascade_path is None:
            face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        if eye_cascade_path is None:
            eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load face cascade: {face_cascade_path}")
        
        if self.eye_cascade.empty():
            raise ValueError(f"Failed to load eye cascade: {eye_cascade_path}")
        
        logger.info(f"Haar Cascades loaded: face={face_cascade_path}, eye={eye_cascade_path}")
    
    def detect_faces(self, image: np.ndarray, 
                     scale_factor: float = 1.1,
                     min_neighbors: int = 5,
                     min_size: Tuple[int, int] = (30, 30)) -> List[Tuple]:
        """
        Detect faces in image
        
        Args:
            image: Input image
            scale_factor: Scale factor for detection
            min_neighbors: Minimum neighbors for detection
            min_size: Minimum face size
        
        Returns:
            List of face rectangles (x, y, w, h)
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
    
    def detect_eyes(self, image: np.ndarray, face_rect: Tuple[int, int, int, int],
                    scale_factor: float = 1.1,
                    min_neighbors: int = 5,
                    min_size: Tuple[int, int] = (20, 20)) -> List[Tuple]:
        """
        Detect eyes within face region
        
        Args:
            image: Input image
            face_rect: Face rectangle (x, y, w, h)
            scale_factor: Scale factor for detection
            min_neighbors: Minimum neighbors for detection
            min_size: Minimum eye size
        
        Returns:
            List of eye rectangles (x, y, w, h) in image coordinates
        """
        fx, fy, fw, fh = face_rect
        
        # Extract face ROI
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Focus on upper half of face for eyes
        eye_region_y = fy
        eye_region_h = int(fh * 0.6)
        
        face_roi = gray[eye_region_y:eye_region_y+eye_region_h, fx:fx+fw]
        
        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(
            face_roi,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        
        # Convert to image coordinates
        eyes_global = []
        for (ex, ey, ew, eh) in eyes:
            global_x = fx + ex
            global_y = eye_region_y + ey
            eyes_global.append((int(global_x), int(global_y), int(ew), int(eh)))
        
        return eyes_global
    
    def detect_faces_and_eyes(self, image: np.ndarray) -> Tuple[List, List]:
        """
        Detect both faces and eyes
        
        Args:
            image: Input image
        
        Returns:
            Tuple of (faces, eyes_per_face)
        """
        faces = self.detect_faces(image)
        
        eyes_per_face = []
        for face in faces:
            eyes = self.detect_eyes(image, face)
            eyes_per_face.append(eyes)
        
        return faces, eyes_per_face


class HOGSVMDetector:
    """Face detection using HOG+SVM (Hybrid with Haar for speed)"""
    
    def __init__(self, model_path: str, scaler_path: str, config_path: str):
        """
        Initialize HOG+SVM detector
        
        Args:
            model_path: Path to trained SVM model
            scaler_path: Path to feature scaler
            config_path: Path to HOG config JSON
        """
        import json
        import joblib
        
        # Load model and scaler
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        
        # Load config
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Initialize feature extractor
        self.feature_extractor = HOGFeatureExtractor(
            img_size=tuple(config['img_size']),
            orientations=config['orientations'],
            pixels_per_cell=tuple(config['pixels_per_cell']),
            cells_per_block=tuple(config['cells_per_block'])
        )
        
        # Use Haar Cascade for initial face detection (fast)
        # Then verify with HOG+SVM (accurate)
        self.haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Use Haar for eye detection (more reliable)
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        logger.info(f"HOG+SVM detector loaded (hybrid mode with Haar Cascade for speed)")
    
    def detect_faces(self, image: np.ndarray, threshold: float = 0.5) -> List[Tuple]:
        """
        Detect faces using hybrid Haar+HOG+SVM (fast and accurate)
        
        Strategy:
        1. Use Haar Cascade for fast initial detection
        2. Verify candidates with HOG+SVM for accuracy
        
        Args:
            image: Input image
            threshold: Detection threshold for HOG+SVM
        
        Returns:
            List of face rectangles (x, y, w, h)
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Step 1: Fast detection with Haar Cascade
        haar_faces = self.haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(haar_faces) == 0:
            return []
        
        # Step 2: Verify with HOG+SVM (only on detected regions - much faster!)
        verified_faces = []
        
        for (x, y, w, h) in haar_faces:
            # Extract face region with some margin
            margin = int(w * 0.1)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(gray.shape[1], x + w + margin)
            y2 = min(gray.shape[0], y + h + margin)
            
            face_region = gray[y1:y2, x1:x2]
            
            # Resize to HOG expected size
            face_resized = cv2.resize(face_region, self.feature_extractor.img_size)
            
            # Extract HOG features
            features = self.feature_extractor.extract_single(face_resized)
            features_scaled = self.scaler.transform([features])
            
            # Predict with SVM
            pred = self.model.predict(features_scaled)[0]
            
            if pred == 1:
                # Get confidence score
                score = self.model.decision_function(features_scaled)[0]
                
                if score >= threshold:
                    verified_faces.append((int(x), int(y), int(w), int(h)))
        
        return verified_faces
    
    def detect_faces_and_eyes(self, image: np.ndarray) -> Tuple[List, List]:
        """
        Detect faces and eyes using Haar Cascade (reliable and fast)
        
        Args:
            image: Input image
        
        Returns:
            Tuple of (faces, eyes_per_face)
        """
        # Detect faces with HOG+SVM verification
        faces = self.detect_faces(image)
        
        # Convert to grayscale for eye detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect eyes using Haar Cascade (more reliable than geometry estimation)
        eyes_per_face = []
        for (fx, fy, fw, fh) in faces:
            # Focus on upper half of face for eyes
            eye_region_y = fy
            eye_region_h = int(fh * 0.6)
            
            face_roi = gray[eye_region_y:eye_region_y+eye_region_h, fx:fx+fw]
            
            # Detect eyes
            eyes = self.eye_cascade.detectMultiScale(
                face_roi,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(20, 20)
            )
            
            # Convert to global coordinates
            eyes_global = []
            for (ex, ey, ew, eh) in eyes:
                global_x = fx + ex
                global_y = eye_region_y + ey
                eyes_global.append((int(global_x), int(global_y), int(ew), int(eh)))
            
            eyes_per_face.append(eyes_global)
        
        return faces, eyes_per_face


class AnimeEyeTryOn:
    """Complete anime eye try-on pipeline"""
    
    def __init__(self, mode: str = 'haar',
                 left_eye_asset: str = None,
                 right_eye_asset: str = None,
                 **kwargs):
        """
        Initialize anime eye try-on system
        
        Args:
            mode: Detection mode ('haar' or 'hog')
            left_eye_asset: Path to left anime eye PNG
            right_eye_asset: Path to right anime eye PNG
            **kwargs: Additional arguments for detectors
        """
        self.mode = mode
        
        # Initialize detector
        if mode == 'haar':
            face_cascade = kwargs.get('face_cascade_path')
            eye_cascade = kwargs.get('eye_cascade_path')
            self.detector = HaarCascadeDetector(face_cascade, eye_cascade)
        elif mode == 'hog':
            model_path = kwargs.get('model_path', 'models/hog_svm.pkl')
            scaler_path = kwargs.get('scaler_path', 'models/scaler.pkl')
            config_path = kwargs.get('config_path', 'models/hog_config.json')
            self.detector = HOGSVMDetector(model_path, scaler_path, config_path)
        else:
            raise ValueError(f"Invalid mode: {mode}. Use 'haar' or 'hog'")
        
        # Initialize overlay
        if left_eye_asset is None:
            left_eye_asset = 'assets/anime_eye_left.png'
        if right_eye_asset is None:
            right_eye_asset = 'assets/anime_eye_right.png'
        
        self.overlay = AnimeEyeOverlay(left_eye_asset, right_eye_asset)
        
        logger.info(f"Anime Eye Try-On initialized with mode: {mode}")
    
    def process_image(self, image: np.ndarray, 
                     scale_factor: float = 1.2) -> Tuple[np.ndarray, dict]:
        """
        Process single image
        
        Args:
            image: Input image
            scale_factor: Scale factor for anime eyes
        
        Returns:
            Tuple of (result_image, detection_info)
        """
        # Detect faces and eyes
        faces, eyes_per_face = self.detector.detect_faces_and_eyes(image)
        
        # Overlay anime eyes
        result = self.overlay.overlay_from_detections(
            image, faces, eyes_per_face, scale_factor
        )
        
        # Prepare detection info
        info = {
            'num_faces': len(faces),
            'faces': faces,
            'eyes': eyes_per_face,
            'mode': self.mode
        }
        
        return result, info
    
    def process_image_file(self, input_path: str, output_path: str = None,
                          scale_factor: float = 1.2) -> dict:
        """
        Process image from file
        
        Args:
            input_path: Input image path
            output_path: Output image path (optional)
            scale_factor: Scale factor for anime eyes
        
        Returns:
            Detection info dictionary
        """
        # Load image
        image = cv2.imread(input_path)
        if image is None:
            raise ValueError(f"Failed to load image: {input_path}")
        
        logger.info(f"Processing image: {input_path}")
        
        # Process image
        result, info = self.process_image(image, scale_factor)
        
        # Save result
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(output_path, result)
            logger.info(f"Result saved to: {output_path}")
        
        return info
    
    def run_webcam(self, camera_id: int = 0, scale_factor: float = 1.2):
        """
        Run real-time webcam mode
        
        Args:
            camera_id: Camera device ID
            scale_factor: Scale factor for anime eyes
        """
        from pipelines.utils import FPSCounter, draw_fps
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open camera {camera_id}")
        
        fps_counter = FPSCounter()
        
        logger.info("Starting webcam mode. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                logger.error("Failed to read frame")
                break
            
            # Process frame
            result, info = self.process_image(frame, scale_factor)
            
            # Update FPS
            fps_counter.update()
            fps = fps_counter.get_fps()
            
            # Draw FPS
            result = draw_fps(result, fps)
            
            # Draw detection info
            cv2.putText(result, f"Faces: {info['num_faces']}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result, f"Mode: {self.mode.upper()}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('Anime Eye Try-On', result)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        logger.info("Webcam mode stopped")
