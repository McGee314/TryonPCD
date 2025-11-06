"""
Anime eye overlay functionality
"""
import cv2
import numpy as np
from typing import Tuple, Optional
from pipelines.utils import create_logger
import math

logger = create_logger(__name__)


class AnimeEyeOverlay:
    """Handle anime eye overlay on detected faces"""
    
    def __init__(self, left_eye_path: str, right_eye_path: str):
        """
        Initialize anime eye overlay
        
        Args:
            left_eye_path: Path to left anime eye PNG (with alpha)
            right_eye_path: Path to right anime eye PNG (with alpha)
        """
        self.left_eye_path = left_eye_path
        self.right_eye_path = right_eye_path
        
        # Load anime eyes with alpha channel
        self.left_eye = cv2.imread(left_eye_path, cv2.IMREAD_UNCHANGED)
        self.right_eye = cv2.imread(right_eye_path, cv2.IMREAD_UNCHANGED)
        
        if self.left_eye is None or self.right_eye is None:
            logger.warning("Anime eye assets not found. Creating default assets...")
            self.left_eye, self.right_eye = self._create_default_eyes()
        
        logger.info(f"Loaded anime eyes: {left_eye_path}, {right_eye_path}")
    
    def _create_default_eyes(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create default anime eye images if assets not found
        
        Returns:
            Tuple of (left_eye, right_eye) BGRA images
        """
        # Create a simple anime-style eye
        size = 200
        eye = np.zeros((size, size, 4), dtype=np.uint8)
        
        # White sclera
        cv2.ellipse(eye, (size//2, size//2), (size//2-10, size//2-10), 
                   0, 0, 360, (255, 255, 255, 255), -1)
        
        # Black outline
        cv2.ellipse(eye, (size//2, size//2), (size//2-5, size//2-5), 
                   0, 0, 360, (0, 0, 0, 255), 3)
        
        # Colored iris (purple/pink)
        cv2.ellipse(eye, (size//2, size//2), (size//3, size//3), 
                   0, 0, 360, (180, 100, 200, 255), -1)
        
        # Black pupil
        cv2.circle(eye, (size//2, size//2), size//6, (0, 0, 0, 255), -1)
        
        # White highlight
        cv2.circle(eye, (size//2 - size//8, size//2 - size//8), 
                  size//10, (255, 255, 255, 255), -1)
        
        # Mirror for right eye
        right_eye = cv2.flip(eye, 1)
        
        return eye, right_eye
    
    def calculate_eye_angle(self, left_eye_center: Tuple[int, int], 
                           right_eye_center: Tuple[int, int]) -> float:
        """
        Calculate rotation angle based on eye positions
        
        Args:
            left_eye_center: (x, y) of left eye
            right_eye_center: (x, y) of right eye
        
        Returns:
            Rotation angle in degrees
        """
        dx = right_eye_center[0] - left_eye_center[0]
        dy = right_eye_center[1] - left_eye_center[1]
        
        angle = math.atan2(dy, dx) * 180.0 / math.pi
        
        return angle
    
    def rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """
        Rotate image with alpha channel
        
        Args:
            image: BGRA image
            angle: Rotation angle in degrees
        
        Returns:
            Rotated BGRA image
        """
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Get rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Rotate with alpha channel
        rotated = cv2.warpAffine(image, M, (w, h), 
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0, 0))
        
        return rotated
    
    def resize_eye(self, eye_image: np.ndarray, 
                   target_width: int, target_height: int) -> np.ndarray:
        """
        Resize anime eye
        
        Args:
            eye_image: BGRA anime eye image
            target_width: Target width
            target_height: Target height
        
        Returns:
            Resized BGRA image
        """
        return cv2.resize(eye_image, (target_width, target_height), 
                         interpolation=cv2.INTER_AREA)
    
    def alpha_blend(self, background: np.ndarray, foreground: np.ndarray,
                    x: int, y: int) -> np.ndarray:
        """
        Blend anime eye onto background using alpha channel
        
        Args:
            background: Background BGR image
            foreground: Foreground BGRA image (anime eye)
            x: X position (top-left)
            y: Y position (top-left)
        
        Returns:
            Blended image
        """
        bg_h, bg_w = background.shape[:2]
        fg_h, fg_w = foreground.shape[:2]
        
        # Calculate ROI boundaries
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(bg_w, x + fg_w)
        y2 = min(bg_h, y + fg_h)
        
        # Calculate foreground crop
        fg_x1 = max(0, -x)
        fg_y1 = max(0, -y)
        fg_x2 = fg_x1 + (x2 - x1)
        fg_y2 = fg_y1 + (y2 - y1)
        
        # Check if ROI is valid
        if x2 <= x1 or y2 <= y1:
            return background
        
        # Extract ROI from background
        roi = background[y1:y2, x1:x2]
        
        # Extract foreground and alpha
        fg_crop = foreground[fg_y1:fg_y2, fg_x1:fg_x2]
        
        if fg_crop.shape[2] == 4:
            # Separate BGR and alpha
            fg_bgr = fg_crop[:, :, :3]
            alpha = fg_crop[:, :, 3:4] / 255.0
            
            # Alpha blending
            blended = (alpha * fg_bgr + (1 - alpha) * roi).astype(np.uint8)
        else:
            # No alpha channel, direct copy
            blended = fg_crop[:, :, :3]
        
        # Update background
        result = background.copy()
        result[y1:y2, x1:x2] = blended
        
        return result
    
    def overlay_eyes(self, image: np.ndarray, 
                    left_eye_rect: Tuple[int, int, int, int],
                    right_eye_rect: Tuple[int, int, int, int] = None,
                    scale_factor: float = 1.2,
                    rotation: bool = True) -> np.ndarray:
        """
        Overlay anime eyes on detected eye regions
        
        Args:
            image: Input BGR image
            left_eye_rect: (x, y, w, h) of left eye detection
            right_eye_rect: (x, y, w, h) of right eye detection (optional)
            scale_factor: Scale anime eye relative to detection
            rotation: Apply rotation based on eye positions
        
        Returns:
            Image with anime eyes overlaid
        """
        result = image.copy()
        
        # Extract left eye info
        lx, ly, lw, lh = left_eye_rect
        left_center = (lx + lw // 2, ly + lh // 2)
        
        # Calculate anime eye size
        anime_w = int(lw * scale_factor)
        anime_h = int(lh * scale_factor)
        
        # Prepare left anime eye
        left_anime = self.resize_eye(self.left_eye, anime_w, anime_h)
        
        # Calculate rotation angle if both eyes detected
        angle = 0
        if rotation and right_eye_rect is not None:
            rx, ry, rw, rh = right_eye_rect
            right_center = (rx + rw // 2, ry + rh // 2)
            angle = self.calculate_eye_angle(left_center, right_center)
            
            # Rotate left eye
            left_anime = self.rotate_image(left_anime, angle)
        
        # Position for left eye (centered on detection)
        left_x = left_center[0] - anime_w // 2
        left_y = left_center[1] - anime_h // 2
        
        # Overlay left eye
        result = self.alpha_blend(result, left_anime, left_x, left_y)
        
        # Overlay right eye if detected
        if right_eye_rect is not None:
            rx, ry, rw, rh = right_eye_rect
            right_center = (rx + rw // 2, ry + rh // 2)
            
            # Prepare right anime eye
            right_anime = self.resize_eye(self.right_eye, anime_w, anime_h)
            
            if rotation:
                right_anime = self.rotate_image(right_anime, angle)
            
            # Position for right eye
            right_x = right_center[0] - anime_w // 2
            right_y = right_center[1] - anime_h // 2
            
            # Overlay right eye
            result = self.alpha_blend(result, right_anime, right_x, right_y)
        
        return result
    
    def overlay_from_detections(self, image: np.ndarray,
                               face_detections: list,
                               eye_detections: list,
                               scale_factor: float = 1.2) -> np.ndarray:
        """
        Overlay anime eyes from face and eye detections
        
        Args:
            image: Input image
            face_detections: List of face (x, y, w, h)
            eye_detections: List of eyes per face
            scale_factor: Scale factor for anime eyes
        
        Returns:
            Image with overlays
        """
        result = image.copy()
        
        for i, (fx, fy, fw, fh) in enumerate(face_detections):
            # Get eyes for this face
            if i >= len(eye_detections):
                continue
            
            eyes = eye_detections[i]
            
            if len(eyes) == 0:
                continue
            
            # Sort eyes by x coordinate (left to right)
            eyes_sorted = sorted(eyes, key=lambda e: e[0])
            
            if len(eyes_sorted) == 1:
                # Single eye detected - use it as left eye
                result = self.overlay_eyes(result, eyes_sorted[0], 
                                         None, scale_factor, rotation=False)
            else:
                # Multiple eyes - use leftmost and rightmost
                left_eye = eyes_sorted[0]
                right_eye = eyes_sorted[-1]
                
                result = self.overlay_eyes(result, left_eye, right_eye, 
                                         scale_factor, rotation=True)
        
        return result
