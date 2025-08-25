#!/usr/bin/env python3
"""
Improved ROI-Based Model Training Script for PKLot Dataset

Addresses overfitting issues with enhanced regularization and monitoring.
"""

import os
import json
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import cv2

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

class ImprovedROIDataLoader:
    """Improved data loader with better overfitting prevention."""
    
    def __init__(self, config):
        self.config = config
        self.roi_data_dir = Path("../data/processed/roi_splits")
        self.image_size = tuple(config['model']['input_size'][:2])
        self.batch_size = config['training']['batch_size']
        
    def create_roi_generators(self):
        """Create data generators with reduced augmentation to prevent overfitting."""
        print("🔄 Creating Improved ROI Data Generators")
        print("=" * 50)
        
        # Reduced augmentation to prevent overfitting
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,  # Reduced
            width_shift_range=0.1,  # Reduced
            height_shift_range=0.1,  # Reduced
            brightness_range=[0.9, 1.1],  # Reduced
            horizontal_flip=True,
            zoom_range=0.05,  # Reduced
            fill_mode='nearest'
        )
        
        # No augmentation for validation and test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators from directory structure
        train_generator = train_datagen.flow_from_directory(
            self.roi_data_dir / "train",
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=42
        )
        
        validation_generator = val_test_datagen.flow_from_directory(
            self.roi_data_dir / "val",
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=42
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            self.roi_data_dir / "test",
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=42
        )
        
        print(f"✅ Improved ROI Data generators created")
        print(f"  Training samples: {train_generator.samples}")
        print(f"  Validation samples: {validation_generator.samples}")
        print(f"  Test samples: {test_generator.samples}")
        print(f"  Classes: {list(train_generator.class_indices.keys())}")
        
        return train_generator, validation_generator, test_generator
    
    def analyze_data_balance(self):
        """Analyze class balance in the ROI dataset."""
        print("📊 Analyzing ROI Data Balance")
        print("=" * 50)
        
        splits = ['train', 'val', 'test']
        classes = ['empty', 'occupied']
        
        balance_data = {}
        
        for split in splits:
            balance_data[split] = {}
            for cls in classes:
                cls_dir = self.roi_data_dir / split / cls
                if cls_dir.exists():
                    count = len(list(cls_dir.glob("*.jpg")))
                    balance_data[split][cls] = count
                else:
                    balance_data[split][cls] = 0
        
        # Print balance analysis
        for split in splits:
            total = sum(balance_data[split].values())
            empty_ratio = balance_data[split]['empty'] / total if total > 0 else 0
            print(f"  {split.upper()}: {total} samples")
            print(f"    Empty: {balance_data[split]['empty']} ({empty_ratio:.1%})")
            print(f"    Occupied: {balance_data[split]['occupied']} ({1-empty_ratio:.1%})")
        
        return balance_data

class ImprovedROIModel:
    """Improved model with better regularization."""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build improved model with better regularization."""
        print("🏗️  Building Improved ROI Model")
        print("=" * 50)
        
        input_shape = tuple(self.config['model']['input_size'])
        num_classes = self.config['model']['num_classes']
        
        # Load pre-trained MobileNetV3Small
        base_model = MobileNetV3Small(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet',
            alpha=1.0,
            minimalistic=False
        )
        
        # Only fine-tune the very last layers
        base_model.trainable = True
        for layer in base_model.layers[:-10]:  # Only last 10 layers
            layer.trainable = False
        
        # Much simpler head to prevent overfitting
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.6),  # High dropout
            layers.Dense(64, activation='relu', name='features'),  # Smaller layer
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax', name='predictions')
        ])
        
        # Lower learning rate
        optimizer = optimizers.Adam(learning_rate=0.0001)
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        print(f"✅ Improved Model built")
        print(f"  Total parameters: {model.count_params():,}")
        print(f"  Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
        
        return model
    
    def train(self, train_generator, validation_generator):
        """Train with aggressive overfitting prevention."""
        print("🚀 Starting Improved Training")
        print("=" * 50)
        
        if not self.model:
            self.build_model()
        
        # Create output directories
        model_dir = Path("models/roi_improved")
        logs_dir = Path("reports/roi_improved")
        model_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Aggressive callbacks to prevent overfitting
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,  # Very early stopping
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,  # Aggressive reduction
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=str(model_dir / 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1,
                mode='max'
            )
        ]
        
        # Calculate steps
        steps_per_epoch = train_generator.samples // train_generator.batch_size
        validation_steps = validation_generator.samples // validation_generator.batch_size
        
        print(f"Training configuration:")
        print(f"  Steps per epoch: {steps_per_epoch}")
        print(f"  Validation steps: {validation_steps}")
        print(f"  Max epochs: 30")
        
        # Train with fewer epochs
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=30,  # Much fewer epochs
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print(f"✅ Improved Training completed!")
        return self.history
    
    def evaluate(self, test_generator):
        """Evaluate the improved model."""
        print("📊 Evaluating Improved Model")
        print("=" * 50)
        
        if not self.model:
            print("❌ No trained model found")
            return None
        
        test_steps = test_generator.samples // test_generator.batch_size
        
        test_loss, test_accuracy = self.model.evaluate(
            test_generator,
            steps=test_steps,
            verbose=1
        )
        
        # Generate predictions
        test_generator.reset()
        predictions = self.model.predict(test_generator, steps=test_steps, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_generator.classes[:len(predicted_classes)]
        class_labels = list(test_generator.class_indices.keys())
        
        # Classification report
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=class_labels,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        metrics = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_labels': class_labels
        }
        
        print(f"✅ Test Results:")
        print(f"  Accuracy: {test_accuracy:.3f}")
        print(f"  Loss: {test_loss:.3f}")
        
        return metrics

def main():
    """Main improved training function."""
    print("🚀 Improved PKLot ROI Training")
    print("=" * 60)
    
    # Simple config for testing
    config = {
        'model': {
            'input_size': [224, 224, 3],
            'num_classes': 2,
            'dropout_rate': 0.5
        },
        'training': {
            'batch_size': 32,
            'learning_rate': 0.0001
        }
    }
    
    # Initialize improved data loader
    roi_loader = ImprovedROIDataLoader(config)
    
    # Analyze data balance
    balance_data = roi_loader.analyze_data_balance()
    
    # Check if we have data
    total_train = balance_data['train']['empty'] + balance_data['train']['occupied']
    if total_train == 0:
        print("❌ No training data found!")
        print("   Please check if ROI data exists in data/processed/roi_splits/")
        return
    
    # Create data generators
    train_gen, val_gen, test_gen = roi_loader.create_roi_generators()
    
    # Build and train improved model
    roi_model = ImprovedROIModel(config)
    model = roi_model.build_model()
    
    print("\n📋 Improved Model Summary:")
    model.summary()
    
    # Train model
    history = roi_model.train(train_gen, val_gen)
    
    # Evaluate model
    metrics = roi_model.evaluate(test_gen)
    
    print(f"\n✅ Improved Training Complete!")
    print(f"🎯 Final Performance:")
    print(f"  Test Accuracy: {metrics['test_accuracy']:.3f}")
    print(f"  Test Loss: {metrics['test_loss']:.3f}")

if __name__ == "__main__":
    main()
