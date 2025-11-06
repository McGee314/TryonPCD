"""
HOG feature extraction for face detection
"""
import cv2
import numpy as np
from typing import Tuple, List
from pipelines.utils import create_logger

logger = create_logger(__name__)


class HOGFeatureExtractor:
    """Extract HOG features from images"""
    
    def __init__(self, 
                 img_size: Tuple[int, int] = (128, 128),
                 orientations: int = 9,
                 pixels_per_cell: Tuple[int, int] = (8, 8),
                 cells_per_block: Tuple[int, int] = (2, 2)):
        """
        Initialize HOG feature extractor
        
        Args:
            img_size: Target image size (width, height)
            orientations: Number of orientation bins
            pixels_per_cell: Size of cells
            cells_per_block: Number of cells per block
        """
        self.img_size = img_size
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        
        # Initialize OpenCV HOGDescriptor
        self.hog = cv2.HOGDescriptor(
            _winSize=img_size,
            _blockSize=(pixels_per_cell[0] * cells_per_block[0],
                       pixels_per_cell[1] * cells_per_block[1]),
            _blockStride=pixels_per_cell,
            _cellSize=pixels_per_cell,
            _nbins=orientations
        )
        
        logger.info(f"HOG initialized: size={img_size}, "
                   f"orientations={orientations}, "
                   f"cell={pixels_per_cell}, "
                   f"block={cells_per_block}")
    
    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """
        Extract HOG features from a single image
        
        Args:
            image: Input image (BGR or grayscale)
        
        Returns:
            HOG feature vector
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize to target size
        resized = cv2.resize(gray, self.img_size)
        
        # Extract HOG features
        features = self.hog.compute(resized)
        
        # Flatten to 1D array
        return features.flatten()
    
    def extract_batch(self, images: List[np.ndarray], 
                     show_progress: bool = True) -> np.ndarray:
        """
        Extract HOG features from multiple images
        
        Args:
            images: List of input images
            show_progress: Show progress bar
        
        Returns:
            Array of HOG features (n_samples, n_features)
        """
        features_list = []
        
        for i, img in enumerate(images):
            if show_progress and (i + 1) % 100 == 0:
                logger.info(f"Extracted features from {i + 1}/{len(images)} images")
            
            features = self.extract_single(img)
            features_list.append(features)
        
        return np.array(features_list)
    
    def extract_from_paths(self, image_paths: List[str], 
                          show_progress: bool = True) -> np.ndarray:
        """
        Extract HOG features from image file paths
        
        Args:
            image_paths: List of image file paths
            show_progress: Show progress bar
        
        Returns:
            Array of HOG features
        """
        features_list = []
        
        for i, path in enumerate(image_paths):
            if show_progress and (i + 1) % 100 == 0:
                logger.info(f"Processed {i + 1}/{len(image_paths)} images")
            
            try:
                img = cv2.imread(path)
                if img is None:
                    logger.warning(f"Failed to load image: {path}")
                    continue
                
                features = self.extract_single(img)
                features_list.append(features)
            except Exception as e:
                logger.warning(f"Error processing {path}: {e}")
                continue
        
        return np.array(features_list)
    
    def get_feature_dim(self) -> int:
        """Get dimensionality of HOG feature vector"""
        # Create a dummy image to get feature dimension
        dummy = np.zeros(self.img_size, dtype=np.uint8)
        features = self.extract_single(dummy)
        return len(features)
    
    def visualize_hog(self, image: np.ndarray) -> np.ndarray:
        """
        Visualize HOG features
        
        Args:
            image: Input image
        
        Returns:
            HOG visualization image
        """
        from skimage.feature import hog
        from skimage import exposure
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize
        resized = cv2.resize(gray, self.img_size)
        
        # Compute HOG with visualization
        _, hog_image = hog(resized, 
                          orientations=self.orientations,
                          pixels_per_cell=self.pixels_per_cell,
                          cells_per_block=self.cells_per_block,
                          visualize=True)
        
        # Rescale histogram for better visualization
        hog_image = exposure.rescale_intensity(hog_image, in_range=(0, 10))
        
        return (hog_image * 255).astype(np.uint8)


class SlidingWindowDetector:
    """Sliding window detector for face detection using HOG+SVM"""
    
    def __init__(self, model, scaler, feature_extractor: HOGFeatureExtractor,
                 window_size: Tuple[int, int] = (128, 128),
                 stride: int = 32,
                 scale_factor: float = 1.2,
                 min_neighbors: int = 3):
        """
        Initialize sliding window detector
        
        Args:
            model: Trained SVM model
            scaler: Feature scaler
            feature_extractor: HOG feature extractor
            window_size: Size of sliding window
            stride: Step size for sliding window
            scale_factor: Scale factor for image pyramid
            min_neighbors: Minimum neighbors for detection
        """
        self.model = model
        self.scaler = scaler
        self.feature_extractor = feature_extractor
        self.window_size = window_size
        self.stride = stride
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
    
    def detect(self, image: np.ndarray, threshold: float = 0.5) -> List[Tuple]:
        """
        Detect faces in image using sliding window (optimized for speed)
        
        Args:
            image: Input image
            threshold: Detection threshold
        
        Returns:
            List of detections (x, y, w, h, score)
        """
        detections = []
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        h, w = gray.shape
        scale = 1.0
        
        # Limit pyramid scales for speed (max 3 scales)
        max_scales = 3
        scale_count = 0
        
        # Use larger stride for speed
        fast_stride = self.stride * 2
        
        # Image pyramid
        while scale_count < max_scales:
            # Calculate scaled dimensions
            scaled_h = int(h / scale)
            scaled_w = int(w / scale)
            
            # Stop if window is larger than scaled image
            if scaled_h < self.window_size[1] or scaled_w < self.window_size[0]:
                break
            
            # Resize image
            scaled_img = cv2.resize(gray, (scaled_w, scaled_h))
            
            # Slide window with larger stride for speed
            for y in range(0, scaled_h - self.window_size[1], fast_stride):
                for x in range(0, scaled_w - self.window_size[0], fast_stride):
                    # Extract window
                    window = scaled_img[y:y+self.window_size[1], 
                                       x:x+self.window_size[0]]
                    
                    # Extract HOG features
                    features = self.feature_extractor.extract_single(window)
                    features = self.scaler.transform([features])
                    
                    # Predict
                    pred = self.model.predict(features)[0]
                    
                    if pred == 1:
                        # Get decision score
                        score = self.model.decision_function(features)[0]
                        
                        if score >= threshold:
                            # Scale back coordinates
                            x_orig = int(x * scale)
                            y_orig = int(y * scale)
                            w_orig = int(self.window_size[0] * scale)
                            h_orig = int(self.window_size[1] * scale)
                            
                            detections.append((x_orig, y_orig, w_orig, h_orig, score))
            
            # Next scale
            scale *= self.scale_factor
            scale_count += 1
        
        return detections
