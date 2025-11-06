"""
Dataset loading and splitting functionality
"""
import numpy as np
from pathlib import Path
from typing import Tuple, List
import random
from pipelines.utils import get_image_paths, create_logger

logger = create_logger(__name__)


class DatasetLoader:
    """Load and split face/non-face dataset"""
    
    def __init__(self, pos_dir: str, neg_dir: str, seed: int = 42):
        """
        Initialize dataset loader
        
        Args:
            pos_dir: Directory containing positive samples (faces)
            neg_dir: Directory containing negative samples (non-faces)
            seed: Random seed for reproducibility
        """
        self.pos_dir = Path(pos_dir)
        self.neg_dir = Path(neg_dir)
        self.seed = seed
        
        random.seed(seed)
        np.random.seed(seed)
        
        # Load file paths
        self.pos_paths = self._load_paths(self.pos_dir)
        self.neg_paths = self._load_paths(self.neg_dir)
        
        logger.info(f"Loaded {len(self.pos_paths)} positive samples")
        logger.info(f"Loaded {len(self.neg_paths)} negative samples")
    
    def _load_paths(self, directory: Path) -> List[str]:
        """Load all image paths from directory recursively"""
        paths = get_image_paths(directory)
        
        # Also check subdirectories
        for subdir in directory.iterdir():
            if subdir.is_dir():
                paths.extend(get_image_paths(subdir))
        
        return paths
    
    def split_data(self, train_ratio: float = 0.7, 
                   val_ratio: float = 0.15, 
                   test_ratio: float = 0.15) -> dict:
        """
        Split dataset into train/val/test sets
        
        Args:
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
        
        Returns:
            Dictionary with splits: {'train': [...], 'val': [...], 'test': [...]}
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        # Shuffle paths
        pos_shuffled = self.pos_paths.copy()
        neg_shuffled = self.neg_paths.copy()
        random.shuffle(pos_shuffled)
        random.shuffle(neg_shuffled)
        
        # Calculate split indices for positive samples
        n_pos = len(pos_shuffled)
        pos_train_end = int(n_pos * train_ratio)
        pos_val_end = int(n_pos * (train_ratio + val_ratio))
        
        pos_train = pos_shuffled[:pos_train_end]
        pos_val = pos_shuffled[pos_train_end:pos_val_end]
        pos_test = pos_shuffled[pos_val_end:]
        
        # Calculate split indices for negative samples
        n_neg = len(neg_shuffled)
        neg_train_end = int(n_neg * train_ratio)
        neg_val_end = int(n_neg * (train_ratio + val_ratio))
        
        neg_train = neg_shuffled[:neg_train_end]
        neg_val = neg_shuffled[neg_train_end:neg_val_end]
        neg_test = neg_shuffled[neg_val_end:]
        
        # Combine positive and negative samples with labels
        train_data = [(p, 1) for p in pos_train] + [(p, 0) for p in neg_train]
        val_data = [(p, 1) for p in pos_val] + [(p, 0) for p in neg_val]
        test_data = [(p, 1) for p in pos_test] + [(p, 0) for p in neg_test]
        
        # Shuffle combined datasets
        random.shuffle(train_data)
        random.shuffle(val_data)
        random.shuffle(test_data)
        
        splits = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }
        
        logger.info(f"Train: {len(train_data)} samples "
                   f"(pos: {len(pos_train)}, neg: {len(neg_train)})")
        logger.info(f"Val: {len(val_data)} samples "
                   f"(pos: {len(pos_val)}, neg: {len(neg_val)})")
        logger.info(f"Test: {len(test_data)} samples "
                   f"(pos: {len(pos_test)}, neg: {len(neg_test)})")
        
        return splits
    
    def get_balanced_subset(self, n_samples: int = None) -> Tuple[List[str], List[int]]:
        """
        Get a balanced subset of positive and negative samples
        
        Args:
            n_samples: Number of samples per class (None = use minimum)
        
        Returns:
            Tuple of (paths, labels)
        """
        if n_samples is None:
            n_samples = min(len(self.pos_paths), len(self.neg_paths))
        
        # Sample from both classes
        pos_sample = random.sample(self.pos_paths, 
                                   min(n_samples, len(self.pos_paths)))
        neg_sample = random.sample(self.neg_paths, 
                                   min(n_samples, len(self.neg_paths)))
        
        # Combine and create labels
        paths = pos_sample + neg_sample
        labels = [1] * len(pos_sample) + [0] * len(neg_sample)
        
        # Shuffle
        combined = list(zip(paths, labels))
        random.shuffle(combined)
        paths, labels = zip(*combined)
        
        return list(paths), list(labels)


def get_dataset_stats(splits: dict) -> dict:
    """
    Get statistics about dataset splits
    
    Args:
        splits: Dictionary with train/val/test splits
    
    Returns:
        Statistics dictionary
    """
    stats = {}
    
    for split_name, split_data in splits.items():
        labels = [label for _, label in split_data]
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        
        stats[split_name] = {
            'total': len(split_data),
            'positive': n_pos,
            'negative': n_neg,
            'balance': n_pos / len(labels) if len(labels) > 0 else 0
        }
    
    return stats
