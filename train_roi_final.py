#!/usr/bin/env python3
"""
Final ROI Training Script - Addresses domain shift and overfitting issues.
"""

import os
import json
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter

# Set random seeds
tf.random.set_seed(42)
np.random.seed(42)

class RobustROIModel:
    """Ultra-simple model to handle domain shift and prevent overfitting."""
    
    def __init__(self):
        self.model = None
        self.history = None
        
    def create_data_generators(self):
        """Create data generators with brightness normalization."""
        print("🔄 Creating Robust Data Generators")
        print("=" * 50)
        
        roi_data_dir = Path("../data/processed/roi_splits")
        
        # Enhanced augmentation to handle brightness variations
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.15,
            height_shift_range=0.15,
            brightness_range=[0.5, 1.5],  # Wide brightness range
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest',
            # Add contrast and saturation variations
            channel_shift_range=20.0
        )
        
        # Validation with only rescaling
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Smaller batch size for better gradient estimates
        batch_size = 16
        
        train_generator = train_datagen.flow_from_directory(
            roi_data_dir / "train",
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary',  # Binary classification
            shuffle=True,
            seed=42
        )
        
        validation_generator = val_test_datagen.flow_from_directory(
            roi_data_dir / "val",
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False,
            seed=42
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            roi_data_dir / "test",
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False,
            seed=42
        )
        
        print(f"✅ Data generators created")
        print(f"  Training samples: {train_generator.samples}")
        print(f"  Validation samples: {validation_generator.samples}")
        print(f"  Test samples: {test_generator.samples}")
        print(f"  Batch size: {batch_size}")
        
        return train_generator, validation_generator, test_generator
    
    def build_ultra_simple_model(self):
        """Build extremely simple model to prevent overfitting."""
        print("🏗️  Building Ultra-Simple Model")
        print("=" * 50)
        
        # Use only the feature extractor, no fine-tuning
        base_model = MobileNetV3Small(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet',
            alpha=0.75  # Smaller model
        )
        
        # Freeze all layers
        base_model.trainable = False
        
        # Minimal head
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.8),  # Very high dropout
            layers.Dense(32, activation='relu'),  # Very small layer
            layers.Dropout(0.7),
            layers.Dense(1, activation='sigmoid')  # Binary output
        ])
        
        # Very low learning rate
        optimizer = optimizers.Adam(learning_rate=1e-5)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        print(f"✅ Ultra-simple model built")
        print(f"  Total parameters: {model.count_params():,}")
        print(f"  Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
        
        return model
    
    def calculate_class_weights(self, train_generator):
        """Calculate class weights to handle imbalance."""
        print("⚖️  Calculating Class Weights")
        print("=" * 50)
        
        # Get class distribution
        class_counts = Counter(train_generator.classes)
        total_samples = sum(class_counts.values())
        
        # Calculate weights
        class_weights = {}
        for class_id, count in class_counts.items():
            class_weights[class_id] = total_samples / (2 * count)
        
        print(f"Class distribution: {dict(class_counts)}")
        print(f"Class weights: {class_weights}")
        
        return class_weights
    
    def train(self, train_generator, validation_generator):
        """Train with extreme regularization."""
        print("🚀 Starting Ultra-Conservative Training")
        print("=" * 50)
        
        if not self.model:
            self.build_ultra_simple_model()
        
        # Create output directories
        model_dir = Path("models/roi_final")
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate class weights
        class_weights = self.calculate_class_weights(train_generator)
        
        # Very conservative callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=3,  # Very early stopping
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=1e-8,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=str(model_dir / 'best_model.keras'),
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
        print(f"  Max epochs: 20")
        print(f"  Learning rate: 1e-5")
        
        # Train with very few epochs
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=20,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks_list,
            class_weight=class_weights,
            verbose=1
        )
        
        print(f"✅ Training completed!")
        return self.history
    
    def evaluate(self, test_generator):
        """Evaluate the model."""
        print("📊 Evaluating Final Model")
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
        predicted_classes = (predictions > 0.5).astype(int).flatten()
        true_classes = test_generator.classes[:len(predicted_classes)]
        
        # Classification report
        class_labels = ['empty', 'occupied']
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=class_labels,
            output_dict=True,
            zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        print(f"✅ Test Results:")
        print(f"  Accuracy: {test_accuracy:.3f}")
        print(f"  Loss: {test_loss:.3f}")
        
        print(f"\n📊 Classification Report:")
        for label in class_labels:
            if label in report:
                precision = report[label]['precision']
                recall = report[label]['recall']
                f1 = report[label]['f1-score']
                print(f"  {label}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
        
        print(f"\n📊 Confusion Matrix:")
        print(f"  True\\Pred  Empty  Occupied")
        print(f"  Empty     {cm[0,0]:5d}  {cm[0,1]:8d}")
        print(f"  Occupied  {cm[1,0]:5d}  {cm[1,1]:8d}")
        
        return {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist()
        }

def main():
    """Main training function with robust approach."""
    print("🚀 Final ROI Training - Robust Approach")
    print("=" * 60)
    
    # Initialize model
    roi_model = RobustROIModel()
    
    # Create data generators
    train_gen, val_gen, test_gen = roi_model.create_data_generators()
    
    # Build model
    model = roi_model.build_ultra_simple_model()
    
    print("\n📋 Model Summary:")
    model.summary()
    
    # Train model
    history = roi_model.train(train_gen, val_gen)
    
    # Evaluate model
    metrics = roi_model.evaluate(test_gen)
    
    print(f"\n✅ Final Training Complete!")
    print(f"🎯 Performance Summary:")
    print(f"  Test Accuracy: {metrics['test_accuracy']:.3f}")
    print(f"  Test Loss: {metrics['test_loss']:.3f}")
    
    # Save training history
    history_path = Path("reports/roi_final_training_history.json")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    
    history_data = {
        'train_accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'train_loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'final_metrics': metrics
    }
    
    with open(history_path, 'w') as f:
        json.dump(history_data, f, indent=2)
    
    print(f"📊 Training history saved to: {history_path}")

if __name__ == "__main__":
    main()
