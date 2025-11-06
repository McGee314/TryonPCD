"""
Utility functions for visualization, NMS, and logging
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import time
from pathlib import Path


class FPSCounter:
    """Calculate FPS for real-time processing"""
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.timestamps = []
    
    def update(self):
        """Update with current timestamp"""
        current_time = time.time()
        self.timestamps.append(current_time)
        
        # Keep only recent timestamps
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)
    
    def get_fps(self):
        """Calculate current FPS"""
        if len(self.timestamps) < 2:
            return 0.0
        
        time_diff = self.timestamps[-1] - self.timestamps[0]
        if time_diff == 0:
            return 0.0
        
        return (len(self.timestamps) - 1) / time_diff


def non_max_suppression(boxes: List[Tuple], overlap_thresh=0.3):
    """
    Apply Non-Maximum Suppression to remove overlapping bounding boxes
    
    Args:
        boxes: List of (x, y, w, h, score) tuples
        overlap_thresh: IoU threshold for suppression
    
    Returns:
        List of filtered boxes
    """
    if len(boxes) == 0:
        return []
    
    boxes = np.array(boxes)
    
    # Extract coordinates
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    scores = boxes[:, 4] if boxes.shape[1] > 4 else np.ones(len(boxes))
    
    # Compute area
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    
    # Sort by score
    idxs = np.argsort(scores)[::-1]
    
    pick = []
    while len(idxs) > 0:
        i = idxs[0]
        pick.append(i)
        
        # Compute IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[idxs[1:]])
        yy1 = np.maximum(y1[i], y1[idxs[1:]])
        xx2 = np.minimum(x2[i], x2[idxs[1:]])
        yy2 = np.minimum(y2[i], y2[idxs[1:]])
        
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        
        overlap = (w * h) / area[idxs[1:]]
        
        # Keep boxes with IoU less than threshold
        idxs = np.delete(idxs, np.concatenate(([0], np.where(overlap > overlap_thresh)[0] + 1)))
    
    return boxes[pick].tolist()


def visualize_detections(image, faces, eyes=None, title="Detection Result"):
    """
    Visualize face and eye detections
    
    Args:
        image: Input image
        faces: List of face bounding boxes (x, y, w, h)
        eyes: List of eye bounding boxes per face
        title: Plot title
    """
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
    
    # Draw faces
    for (x, y, w, h) in faces:
        cv2.rectangle(img_rgb, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img_rgb, 'Face', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw eyes if provided
    if eyes:
        for face_eyes in eyes:
            for (ex, ey, ew, eh) in face_eyes:
                cv2.rectangle(img_rgb, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
                cv2.putText(img_rgb, 'Eye', (ex, ey-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(img_rgb)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    return plt


def draw_fps(image, fps):
    """Draw FPS counter on image"""
    cv2.putText(image, f"FPS: {fps:.1f}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return image


def create_logger(name: str):
    """Create simple logger with timestamps"""
    import logging
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(name)


def save_image(image, filepath):
    """Save image to file"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(filepath, image)


def load_image(filepath):
    """Load image from file"""
    image = cv2.imread(filepath)
    if image is None:
        raise ValueError(f"Failed to load image: {filepath}")
    return image


def resize_image(image, max_width=1280, max_height=720):
    """Resize image while maintaining aspect ratio"""
    height, width = image.shape[:2]
    
    if width <= max_width and height <= max_height:
        return image
    
    # Calculate scaling factor
    scale = min(max_width / width, max_height / height)
    
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def plot_confusion_matrix(cm, classes, title='Confusion Matrix'):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    return plt


def plot_roc_curve(fpr, tpr, auc_score, title='ROC Curve'):
    """Plot ROC curve"""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return plt


def normalize_brightness(image, target_mean=128):
    """
    Normalize image brightness for better overlay blending
    
    Args:
        image: Input image
        target_mean: Target mean brightness (0-255)
    
    Returns:
        Normalized image
    """
    if len(image.shape) == 3:
        # Convert to grayscale for brightness calculation
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    current_mean = np.mean(gray)
    
    if current_mean == 0:
        return image
    
    # Calculate adjustment factor
    factor = target_mean / current_mean
    
    # Apply adjustment
    adjusted = np.clip(image * factor, 0, 255).astype(np.uint8)
    
    return adjusted


def get_image_paths(directory, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
    """
    Get all image file paths from directory
    
    Args:
        directory: Directory path
        extensions: Tuple of valid extensions
    
    Returns:
        List of image file paths
    """
    directory = Path(directory)
    image_paths = []
    
    for ext in extensions:
        image_paths.extend(directory.glob(f"*{ext}"))
        image_paths.extend(directory.glob(f"*{ext.upper()}"))
    
    return sorted([str(p) for p in image_paths])
