"""
SVM training and evaluation
"""
import numpy as np
import cv2
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, roc_curve)
import joblib
from pathlib import Path
from typing import Tuple, Dict
from pipelines.utils import create_logger, plot_confusion_matrix, plot_roc_curve
from pipelines.features import HOGFeatureExtractor

logger = create_logger(__name__)


class SVMTrainer:
    """Train SVM classifier for face detection"""
    
    def __init__(self, kernel: str = 'linear', C: float = 1.0, max_iter: int = 10000):
        """
        Initialize SVM trainer
        
        Args:
            kernel: SVM kernel ('linear' or 'rbf')
            C: Regularization parameter
            max_iter: Maximum iterations
        """
        self.kernel = kernel
        self.C = C
        self.max_iter = max_iter
        
        # Initialize model and scaler
        if kernel == 'linear':
            self.model = LinearSVC(C=C, max_iter=max_iter, dual='auto', random_state=42)
        else:
            self.model = SVC(kernel=kernel, C=C, max_iter=max_iter, 
                           probability=True, random_state=42)
        
        self.scaler = StandardScaler()
        self.feature_extractor = None
        
        logger.info(f"SVM initialized: kernel={kernel}, C={C}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict:
        """
        Train SVM model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
        
        Returns:
            Training history/metrics
        """
        logger.info(f"Training SVM on {len(X_train)} samples...")
        
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Calculate training metrics
        y_train_pred = self.model.predict(X_train_scaled)
        train_acc = accuracy_score(y_train, y_train_pred)
        
        logger.info(f"Training accuracy: {train_acc:.4f}")
        
        metrics = {
            'train_accuracy': train_acc
        }
        
        # Validation metrics if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_pred = self.model.predict(X_val_scaled)
            val_acc = accuracy_score(y_val, y_val_pred)
            
            logger.info(f"Validation accuracy: {val_acc:.4f}")
            metrics['val_accuracy'] = val_acc
        
        return metrics
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Evaluation metrics
        """
        logger.info(f"Evaluating on {len(X_test)} test samples...")
        
        # Normalize features
        X_test_scaled = self.scaler.transform(X_test)
        
        # Predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # ROC-AUC (for binary classification)
        try:
            if hasattr(self.model, 'decision_function'):
                y_scores = self.model.decision_function(X_test_scaled)
            else:
                y_scores = self.model.predict_proba(X_test_scaled)[:, 1]
            
            roc_auc = roc_auc_score(y_test, y_scores)
        except:
            roc_auc = 0.0
            logger.warning("Could not calculate ROC-AUC")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist()
        }
        
        logger.info(f"Test Results:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1 Score:  {f1:.4f}")
        logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
        
        return metrics
    
    def save(self, model_path: str, scaler_path: str):
        """
        Save model and scaler
        
        Args:
            model_path: Path to save model
            scaler_path: Path to save scaler
        """
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Scaler saved to {scaler_path}")
    
    @staticmethod
    def load(model_path: str, scaler_path: str) -> Tuple:
        """
        Load model and scaler
        
        Args:
            model_path: Path to model
            scaler_path: Path to scaler
        
        Returns:
            Tuple of (model, scaler)
        """
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Scaler loaded from {scaler_path}")
        
        return model, scaler


def train_hog_svm(data_splits: Dict, img_size: Tuple[int, int] = (128, 128),
                  kernel: str = 'linear', C: float = 1.0,
                  output_dir: str = 'models') -> Tuple:
    """
    Complete HOG+SVM training pipeline
    
    Args:
        data_splits: Dictionary with train/val/test splits
        img_size: Image size for HOG
        kernel: SVM kernel
        C: Regularization parameter
        output_dir: Output directory for models
    
    Returns:
        Tuple of (trainer, feature_extractor, metrics)
    """
    # Initialize feature extractor
    feature_extractor = HOGFeatureExtractor(img_size=img_size)
    
    # Extract features for training set
    logger.info("Extracting HOG features for training set...")
    train_paths, train_labels = zip(*data_splits['train'])
    X_train = feature_extractor.extract_from_paths(list(train_paths))
    # Filter out failed samples (None values)
    valid_train_idx = [i for i, x in enumerate(X_train) if x is not None]
    X_train = np.array([X_train[i] for i in valid_train_idx])
    y_train = np.array([train_labels[i] for i in valid_train_idx])
    logger.info(f"Training samples after filtering: {len(X_train)} (removed {len(train_labels) - len(X_train)} failed)")
    
    # Extract features for validation set (if available)
    X_val, y_val = None, None
    if 'val' in data_splits and len(data_splits['val']) > 0:
        logger.info("Extracting HOG features for validation set...")
        val_paths, val_labels = zip(*data_splits['val'])
        X_val = feature_extractor.extract_from_paths(list(val_paths))
        # Filter out failed samples
        valid_val_idx = [i for i, x in enumerate(X_val) if x is not None]
        X_val = np.array([X_val[i] for i in valid_val_idx])
        y_val = np.array([val_labels[i] for i in valid_val_idx])
        logger.info(f"Validation samples after filtering: {len(X_val)} (removed {len(val_labels) - len(X_val)} failed)")
    
    # Extract features for test set
    logger.info("Extracting HOG features for test set...")
    test_paths, test_labels = zip(*data_splits['test'])
    X_test = feature_extractor.extract_from_paths(list(test_paths))
    # Filter out failed samples
    valid_test_idx = [i for i, x in enumerate(X_test) if x is not None]
    X_test = np.array([X_test[i] for i in valid_test_idx])
    y_test = np.array([test_labels[i] for i in valid_test_idx])
    logger.info(f"Test samples after filtering: {len(X_test)} (removed {len(test_labels) - len(X_test)} failed)")
    
    # Initialize and train SVM
    trainer = SVMTrainer(kernel=kernel, C=C)
    trainer.feature_extractor = feature_extractor
    
    train_metrics = trainer.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    test_metrics = trainer.evaluate(X_test, y_test)
    
    # Save models
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    trainer.save(
        str(output_path / 'hog_svm.pkl'),
        str(output_path / 'scaler.pkl')
    )
    
    # Save feature extractor config
    import json
    config = {
        'img_size': img_size,
        'orientations': feature_extractor.orientations,
        'pixels_per_cell': feature_extractor.pixels_per_cell,
        'cells_per_block': feature_extractor.cells_per_block,
        'feature_dim': feature_extractor.get_feature_dim()
    }
    
    with open(output_path / 'hog_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Visualize confusion matrix
    if 'confusion_matrix' in test_metrics:
        cm = np.array(test_metrics['confusion_matrix'])
        plt = plot_confusion_matrix(cm, ['Non-Face', 'Face'])
        plt.savefig(output_path / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {output_path / 'confusion_matrix.png'}")
    
    # Visualize ROC curve
    try:
        X_test_scaled = trainer.scaler.transform(X_test)
        if hasattr(trainer.model, 'decision_function'):
            y_scores = trainer.model.decision_function(X_test_scaled)
        else:
            y_scores = trainer.model.predict_proba(X_test_scaled)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_scores)
        plt = plot_roc_curve(fpr, tpr, test_metrics['roc_auc'])
        plt.savefig(output_path / 'roc_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"ROC curve saved to {output_path / 'roc_curve.png'}")
    except Exception as e:
        logger.warning(f"Could not plot ROC curve: {e}")
    
    metrics = {**train_metrics, **test_metrics}
    
    return trainer, feature_extractor, metrics
