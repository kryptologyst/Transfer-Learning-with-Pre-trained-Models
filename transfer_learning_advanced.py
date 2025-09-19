"""
Advanced Transfer Learning with Pre-trained Models
==================================================
This module implements state-of-the-art transfer learning techniques including:
- Multiple pre-trained model architectures
- Advanced data augmentation
- Learning rate scheduling
- Model ensembling
- Gradual unfreezing
- Mixed precision training
"""

import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import albumentations as A
import cv2
from pathlib import Path
import json
import logging
from typing import Tuple, List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedTransferLearning:
    """Advanced Transfer Learning Pipeline with modern techniques"""
    
    def __init__(self, 
                 model_name: str = 'efficientnetv2-b0',
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 2,
                 use_mixed_precision: bool = True):
        """
        Initialize the transfer learning pipeline
        
        Args:
            model_name: Name of the pre-trained model
            input_shape: Input image shape
            num_classes: Number of output classes
            use_mixed_precision: Whether to use mixed precision training
        """
        self.model_name = model_name
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.use_mixed_precision = use_mixed_precision
        
        if use_mixed_precision:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
            
        self.model = None
        self.history = None
        self.available_models = {
            'efficientnetv2-b0': 'https://tfhub.dev/google/imagenet/efficientnet_v2_imagenet1k_b0/feature_vector/2',
            'efficientnetv2-b1': 'https://tfhub.dev/google/imagenet/efficientnet_v2_imagenet1k_b1/feature_vector/2',
            'resnet50v2': 'https://tfhub.dev/google/imagenet/resnet_v2_50/feature_vector/5',
            'mobilenetv3': 'https://tfhub.dev/google/imagenet/mobilenet_v3_large_100_224/feature_vector/5',
            'vit-b16': 'https://tfhub.dev/google/vit/base-patch16-224/1'
        }
    
    def create_advanced_augmentation(self) -> A.Compose:
        """Create advanced data augmentation pipeline using Albumentations"""
        return A.Compose([
            A.RandomResizedCrop(height=self.input_shape[0], width=self.input_shape[1], scale=(0.8, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.OneOf([
                A.MotionBlur(p=0.2),
                A.MedianBlur(blur_limit=3, p=0.1),
                A.Blur(blur_limit=3, p=0.1),
            ], p=0.2),
            A.OneOf([
                A.OpticalDistortion(p=0.3),
                A.GridDistortion(p=0.1),
                A.PiecewiseAffine(p=0.3),
            ], p=0.2),
            A.OneOf([
                A.CLAHE(clip_limit=2),
                A.Sharpen(),
                A.Emboss(),
                A.RandomBrightnessContrast(),
            ], p=0.3),
            A.HueSaturationValue(p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def build_model(self, dropout_rate: float = 0.3) -> tf.keras.Model:
        """
        Build the transfer learning model with advanced architecture
        
        Args:
            dropout_rate: Dropout rate for regularization
            
        Returns:
            Compiled Keras model
        """
        # Load pre-trained model from TensorFlow Hub
        if self.model_name not in self.available_models:
            raise ValueError(f"Model {self.model_name} not available. Choose from: {list(self.available_models.keys())}")
        
        hub_url = self.available_models[self.model_name]
        
        # Create the model
        inputs = tf.keras.layers.Input(shape=self.input_shape)
        
        # Pre-trained feature extractor
        feature_extractor = hub.KerasLayer(hub_url, trainable=False)
        features = feature_extractor(inputs)
        
        # Advanced classification head
        x = tf.keras.layers.GlobalAveragePooling2D()(features) if len(features.shape) > 2 else features
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        
        # Multi-layer head with residual connections
        x1 = tf.keras.layers.Dense(512, activation='relu')(x)
        x1 = tf.keras.layers.BatchNormalization()(x1)
        x1 = tf.keras.layers.Dropout(dropout_rate * 0.5)(x1)
        
        x2 = tf.keras.layers.Dense(256, activation='relu')(x1)
        x2 = tf.keras.layers.BatchNormalization()(x2)
        x2 = tf.keras.layers.Dropout(dropout_rate * 0.5)(x2)
        
        # Skip connection
        if x.shape[-1] == x2.shape[-1]:
            x = tf.keras.layers.Add()([x, x2])
        else:
            x = x2
        
        # Output layer
        if self.use_mixed_precision:
            outputs = tf.keras.layers.Dense(self.num_classes, activation='softmax', dtype='float32')(x)
        else:
            outputs = tf.keras.layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = tf.keras.Model(inputs, outputs)
        
        # Advanced optimizer with learning rate scheduling
        initial_learning_rate = 0.001
        lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=initial_learning_rate,
            first_decay_steps=100,
            t_mul=2.0,
            m_mul=1.0,
            alpha=0.1
        )
        
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=lr_schedule,
            weight_decay=0.01
        )
        
        # Compile with advanced metrics
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.TopKCategoricalAccuracy(k=min(5, self.num_classes), name='top_k_accuracy'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        
        self.model = model
        return model
    
    def gradual_unfreezing(self, epochs_per_stage: int = 5):
        """
        Implement gradual unfreezing strategy
        
        Args:
            epochs_per_stage: Number of epochs per unfreezing stage
        """
        if self.model is None:
            raise ValueError("Model must be built first")
        
        # Stage 1: Train only the head
        logger.info("Stage 1: Training classification head only")
        
        # Stage 2: Unfreeze top layers gradually
        logger.info("Stage 2: Gradually unfreezing layers")
        
        # Find the feature extractor layer
        for layer in self.model.layers:
            if hasattr(layer, 'trainable'):
                if 'hub' in layer.name.lower() or 'feature' in layer.name.lower():
                    # Unfreeze the last few layers
                    if hasattr(layer, 'layers'):
                        total_layers = len(layer.layers)
                        unfreeze_from = int(total_layers * 0.8)  # Unfreeze last 20%
                        for i, sublayer in enumerate(layer.layers):
                            sublayer.trainable = i >= unfreeze_from
                    else:
                        layer.trainable = True
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=0.0001, weight_decay=0.01),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
    
    def create_callbacks(self, model_name: str = 'best_model') -> List[tf.keras.callbacks.Callback]:
        """Create advanced callbacks for training"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=f'{model_name}.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            tf.keras.callbacks.CSVLogger('training_log.csv'),
        ]
        
        return callbacks
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot comprehensive training history"""
        if self.history is None:
            raise ValueError("No training history available")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Training')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Training')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_model(self, test_data, class_names: List[str] = None) -> Dict:
        """Comprehensive model evaluation"""
        if self.model is None:
            raise ValueError("Model must be built and trained first")
        
        # Get predictions
        predictions = self.model.predict(test_data)
        y_pred = np.argmax(predictions, axis=1)
        
        # Get true labels (assuming test_data is a tf.data.Dataset)
        y_true = []
        for _, labels in test_data:
            y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_true = np.array(y_true)
        
        # Classification report
        if class_names is None:
            class_names = [f'Class_{i}' for i in range(self.num_classes)]
        
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
        
        return {
            'classification_report': report,
            'confusion_matrix': cm,
            'accuracy': report['accuracy'],
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_f1': report['weighted avg']['f1-score']
        }
    
    def save_model_info(self, filepath: str = 'model_info.json'):
        """Save model configuration and training info"""
        info = {
            'model_name': self.model_name,
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'use_mixed_precision': self.use_mixed_precision,
            'total_params': self.model.count_params() if self.model else None,
            'training_history': self.history.history if self.history else None
        }
        
        with open(filepath, 'w') as f:
            json.dump(info, f, indent=2, default=str)
        
        logger.info(f"Model info saved to {filepath}")


def create_sample_dataset(num_samples: int = 1000, 
                         image_size: Tuple[int, int] = (224, 224),
                         num_classes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a sample dataset for demonstration
    
    Args:
        num_samples: Number of samples to generate
        image_size: Size of generated images
        num_classes: Number of classes
        
    Returns:
        Tuple of (images, labels)
    """
    # Generate random images with different patterns for each class
    images = []
    labels = []
    
    for i in range(num_samples):
        class_id = i % num_classes
        
        # Create different patterns for different classes
        if class_id == 0:
            # Class 0: Horizontal stripes
            img = np.zeros((*image_size, 3))
            for y in range(0, image_size[0], 20):
                img[y:y+10, :, :] = np.random.rand(min(10, image_size[0]-y), image_size[1], 3)
        else:
            # Class 1: Vertical stripes
            img = np.zeros((*image_size, 3))
            for x in range(0, image_size[1], 20):
                img[:, x:x+10, :] = np.random.rand(image_size[0], min(10, image_size[1]-x), 3)
        
        # Add noise
        img += np.random.normal(0, 0.1, img.shape)
        img = np.clip(img, 0, 1)
        
        images.append(img)
        labels.append(class_id)
    
    return np.array(images), tf.keras.utils.to_categorical(labels, num_classes)


if __name__ == "__main__":
    # Example usage
    logger.info("Starting Advanced Transfer Learning Pipeline")
    
    # Create sample dataset
    X, y = create_sample_dataset(num_samples=1000, num_classes=2)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Initialize transfer learning pipeline
    tl = AdvancedTransferLearning(
        model_name='efficientnetv2-b0',
        input_shape=(224, 224, 3),
        num_classes=2,
        use_mixed_precision=True
    )
    
    # Build model
    model = tl.build_model(dropout_rate=0.3)
    print(f"Model built with {model.count_params():,} parameters")
    
    # Create datasets
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(32).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(32).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(32).prefetch(tf.data.AUTOTUNE)
    
    # Train model
    callbacks = tl.create_callbacks()
    
    logger.info("Starting training...")
    tl.history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=callbacks,
        verbose=1
    )
    
    # Gradual unfreezing and fine-tuning
    logger.info("Starting fine-tuning with gradual unfreezing...")
    tl.gradual_unfreezing()
    
    tl.history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    logger.info("Evaluating model...")
    results = tl.evaluate_model(test_ds, class_names=['Horizontal', 'Vertical'])
    
    print(f"Final Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1-Score: {results['macro_f1']:.4f}")
    
    # Plot training history
    tl.plot_training_history('training_history.png')
    
    # Save model info
    tl.save_model_info()
    
    logger.info("Pipeline completed successfully!")
