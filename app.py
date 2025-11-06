#!/usr/bin/env python3
"""
PCD-Tryon: Anime Eye Try-On Application
Classical Computer Vision approach using Haar Cascade and HOG+SVM
"""
import argparse
import sys
import json
from pathlib import Path
import cv2

from pipelines.dataset import DatasetLoader, get_dataset_stats
from pipelines.train import train_hog_svm
from pipelines.infer import AnimeEyeTryOn
from pipelines.utils import create_logger

logger = create_logger(__name__)


def train_command(args):
    """Train HOG+SVM classifier"""
    logger.info("=" * 60)
    logger.info("Training HOG+SVM Face Classifier")
    logger.info("=" * 60)
    
    # Load dataset
    logger.info(f"Loading dataset from:")
    logger.info(f"  Positive: {args.pos_dir}")
    logger.info(f"  Negative: {args.neg_dir}")
    
    dataset = DatasetLoader(args.pos_dir, args.neg_dir)
    
    # Split data
    splits = dataset.split_data(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )
    
    # Show dataset statistics
    stats = get_dataset_stats(splits)
    logger.info("\nDataset Statistics:")
    for split_name, split_stats in stats.items():
        logger.info(f"  {split_name.capitalize()}:")
        logger.info(f"    Total: {split_stats['total']}")
        logger.info(f"    Positive: {split_stats['positive']}")
        logger.info(f"    Negative: {split_stats['negative']}")
        logger.info(f"    Balance: {split_stats['balance']:.2%}")
    
    # Train model
    trainer, feature_extractor, metrics = train_hog_svm(
        splits,
        img_size=(args.img_size, args.img_size),
        kernel=args.kernel,
        C=args.C,
        output_dir=args.output_dir
    )
    
    # Save metrics
    metrics_path = Path(args.output_dir) / 'metrics.json'
    with open(metrics_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        metrics_serializable = {}
        for key, value in metrics.items():
            if isinstance(value, (list, tuple)):
                metrics_serializable[key] = value
            else:
                metrics_serializable[key] = float(value)
        json.dump(metrics_serializable, f, indent=2)
    
    logger.info(f"\nMetrics saved to {metrics_path}")
    logger.info("=" * 60)
    logger.info("Training completed successfully!")
    logger.info("=" * 60)


def eval_command(args):
    """Evaluate trained model"""
    logger.info("=" * 60)
    logger.info("Evaluating Model")
    logger.info("=" * 60)
    
    metrics_path = Path(args.model_dir) / 'metrics.json'
    
    if not metrics_path.exists():
        logger.error(f"Metrics file not found: {metrics_path}")
        logger.error("Please train the model first using: python app.py train")
        return
    
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    logger.info("\nModel Performance:")
    logger.info(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
    logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
    logger.info(f"  Recall:    {metrics.get('recall', 0):.4f}")
    logger.info(f"  F1 Score:  {metrics.get('f1_score', 0):.4f}")
    logger.info(f"  ROC-AUC:   {metrics.get('roc_auc', 0):.4f}")
    
    logger.info(f"\nVisualization files:")
    logger.info(f"  Confusion Matrix: {args.model_dir}/confusion_matrix.png")
    logger.info(f"  ROC Curve: {args.model_dir}/roc_curve.png")
    
    logger.info("=" * 60)


def infer_command(args):
    """Run inference on image"""
    logger.info("=" * 60)
    logger.info("Running Anime Eye Try-On on Image")
    logger.info("=" * 60)
    
    # Check if input image exists
    if not Path(args.image).exists():
        logger.error(f"Input image not found: {args.image}")
        return
    
    # Initialize try-on system
    kwargs = {}
    if args.mode == 'hog':
        kwargs['model_path'] = f'{args.model_dir}/hog_svm.pkl'
        kwargs['scaler_path'] = f'{args.model_dir}/scaler.pkl'
        kwargs['config_path'] = f'{args.model_dir}/hog_config.json'
    
    try:
        tryon = AnimeEyeTryOn(
            mode=args.mode,
            left_eye_asset=args.left_eye,
            right_eye_asset=args.right_eye,
            **kwargs
        )
    except Exception as e:
        logger.error(f"Failed to initialize try-on system: {e}")
        if args.mode == 'hog':
            logger.error("Make sure to train the HOG+SVM model first: python app.py train --mode hog")
        return
    
    # Process image
    output_path = args.output
    if output_path is None:
        input_path = Path(args.image)
        output_path = f"outputs/{input_path.stem}_tryon{input_path.suffix}"
    
    info = tryon.process_image_file(args.image, output_path, args.scale)
    
    logger.info(f"\nDetection Results:")
    logger.info(f"  Mode: {args.mode.upper()}")
    logger.info(f"  Faces detected: {info['num_faces']}")
    logger.info(f"  Output saved to: {output_path}")
    
    logger.info("=" * 60)


def webcam_command(args):
    """Run real-time webcam mode"""
    logger.info("=" * 60)
    logger.info("Starting Real-Time Webcam Mode")
    logger.info("=" * 60)
    
    # Initialize try-on system
    kwargs = {}
    if args.mode == 'hog':
        kwargs['model_path'] = f'{args.model_dir}/hog_svm.pkl'
        kwargs['scaler_path'] = f'{args.model_dir}/scaler.pkl'
        kwargs['config_path'] = f'{args.model_dir}/hog_config.json'
    
    try:
        tryon = AnimeEyeTryOn(
            mode=args.mode,
            left_eye_asset=args.left_eye,
            right_eye_asset=args.right_eye,
            **kwargs
        )
    except Exception as e:
        logger.error(f"Failed to initialize try-on system: {e}")
        if args.mode == 'hog':
            logger.error("Make sure to train the HOG+SVM model first: python app.py train --mode hog")
        return
    
    logger.info(f"\nSettings:")
    logger.info(f"  Mode: {args.mode.upper()}")
    logger.info(f"  Camera: {args.camera}")
    logger.info(f"  Scale: {args.scale}")
    logger.info("\nPress 'q' to quit")
    logger.info("=" * 60)
    
    # Run webcam
    try:
        tryon.run_webcam(args.camera, args.scale)
    except KeyboardInterrupt:
        logger.info("\nStopped by user")
    except Exception as e:
        logger.error(f"Error during webcam mode: {e}")


def download_cascades():
    """Download Haar Cascade files if not present"""
    cascades_dir = Path('assets/cascades')
    cascades_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if cascades exist
    face_cascade = cascades_dir / 'haarcascade_frontalface_default.xml'
    eye_cascade = cascades_dir / 'haarcascade_eye.xml'
    
    if face_cascade.exists() and eye_cascade.exists():
        return
    
    logger.info("Copying Haar Cascade files from OpenCV...")
    
    # Copy from OpenCV installation
    import shutil
    cv_cascades = cv2.data.haarcascades
    
    shutil.copy(cv_cascades + 'haarcascade_frontalface_default.xml', face_cascade)
    shutil.copy(cv_cascades + 'haarcascade_eye.xml', eye_cascade)
    
    logger.info(f"Cascades saved to {cascades_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='PCD-Tryon: Anime Eye Try-On using Classical CV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train HOG+SVM model
  python app.py train --pos_dir data/faces --neg_dir data/non_faces --mode hog
  
  # Evaluate trained model
  python app.py eval --mode hog
  
  # Apply anime eyes on image (Haar Cascade)
  python app.py infer --image input.jpg --mode haar
  
  # Apply anime eyes on image (HOG+SVM)
  python app.py infer --image input.jpg --mode hog
  
  # Run webcam mode
  python app.py webcam --camera 0 --mode haar
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train HOG+SVM classifier')
    train_parser.add_argument('--pos_dir', type=str, default='data/faces',
                             help='Directory with positive samples (faces)')
    train_parser.add_argument('--neg_dir', type=str, default='data/non_faces',
                             help='Directory with negative samples (non-faces)')
    train_parser.add_argument('--mode', type=str, default='hog', choices=['hog'],
                             help='Training mode (only HOG supported)')
    train_parser.add_argument('--img_size', type=int, default=128,
                             help='Image size for HOG features')
    train_parser.add_argument('--kernel', type=str, default='linear',
                             choices=['linear', 'rbf'],
                             help='SVM kernel')
    train_parser.add_argument('--C', type=float, default=1.0,
                             help='SVM regularization parameter')
    train_parser.add_argument('--train_ratio', type=float, default=0.7,
                             help='Training set ratio')
    train_parser.add_argument('--val_ratio', type=float, default=0.15,
                             help='Validation set ratio')
    train_parser.add_argument('--test_ratio', type=float, default=0.15,
                             help='Test set ratio')
    train_parser.add_argument('--output_dir', type=str, default='models',
                             help='Output directory for models')
    
    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained model')
    eval_parser.add_argument('--mode', type=str, default='hog', choices=['hog'],
                            help='Model mode to evaluate')
    eval_parser.add_argument('--model_dir', type=str, default='models',
                            help='Directory containing trained models')
    
    # Infer command
    infer_parser = subparsers.add_parser('infer', help='Run inference on image')
    infer_parser.add_argument('--image', type=str, required=True,
                             help='Input image path')
    infer_parser.add_argument('--output', type=str, default=None,
                             help='Output image path')
    infer_parser.add_argument('--mode', type=str, default='haar',
                             choices=['haar', 'hog'],
                             help='Detection mode')
    infer_parser.add_argument('--left_eye', type=str, default='assets/anime_eye_left.png',
                             help='Left anime eye asset')
    infer_parser.add_argument('--right_eye', type=str, default='assets/anime_eye_right.png',
                             help='Right anime eye asset')
    infer_parser.add_argument('--scale', type=float, default=1.2,
                             help='Scale factor for anime eyes')
    infer_parser.add_argument('--model_dir', type=str, default='models',
                             help='Directory containing trained models (for HOG mode)')
    
    # Webcam command
    webcam_parser = subparsers.add_parser('webcam', help='Run webcam mode')
    webcam_parser.add_argument('--camera', type=int, default=0,
                              help='Camera device ID')
    webcam_parser.add_argument('--mode', type=str, default='haar',
                              choices=['haar', 'hog'],
                              help='Detection mode')
    webcam_parser.add_argument('--left_eye', type=str, default='assets/anime_eye_left.png',
                              help='Left anime eye asset')
    webcam_parser.add_argument('--right_eye', type=str, default='assets/anime_eye_right.png',
                              help='Right anime eye asset')
    webcam_parser.add_argument('--scale', type=float, default=1.2,
                              help='Scale factor for anime eyes')
    webcam_parser.add_argument('--model_dir', type=str, default='models',
                              help='Directory containing trained models (for HOG mode)')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Setup
    download_cascades()
    
    # Run command
    if args.command == 'train':
        train_command(args)
    elif args.command == 'eval':
        eval_command(args)
    elif args.command == 'infer':
        infer_command(args)
    elif args.command == 'webcam':
        webcam_command(args)


if __name__ == '__main__':
    main()
