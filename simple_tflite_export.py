#!/usr/bin/env python3
"""
Simple TFLite Export Script - Minimal approach for testing
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

def simple_export():
    """Simple export function to test basic functionality."""
    print("🚀 Simple TFLite Export Test")
    print("=" * 40)
    
    # Check available models
    models_to_try = [
        "models/roi_improved/best_model.h5",
        "models/roi_final/best_model.keras",
        "models/roi/best_roi_model.h5"
    ]
    
    model_path = None
    for path in models_to_try:
        if Path(path).exists():
            model_path = Path(path)
            print(f"✅ Found model: {model_path}")
            break
    
    if not model_path:
        print("❌ No model found")
        return
    
    try:
        # Load model
        print(f"📂 Loading model: {model_path}")
        model = keras.models.load_model(model_path)
        print(f"✅ Model loaded successfully")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        
        # Create output directory
        output_dir = Path("models/exported")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Method 1: Basic TFLite export (no quantization)
        print("\n🔄 Attempting basic TFLite export...")
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
            
            output_path = output_dir / "parking_model_simple.tflite"
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            size_mb = len(tflite_model) / (1024 * 1024)
            print(f"✅ Basic TFLite export successful!")
            print(f"   File: {output_path}")
            print(f"   Size: {size_mb:.2f} MB")
            
            # Test the exported model
            print("\n⏱️  Testing exported model...")
            interpreter = tf.lite.Interpreter(model_path=str(output_path))
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # Create dummy input
            input_shape = input_details[0]['shape']
            dummy_input = np.random.random(input_shape).astype(np.float32)
            
            # Run inference
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])
            
            print(f"✅ Model test successful!")
            print(f"   Input shape: {input_shape}")
            print(f"   Output shape: {output_data.shape}")
            print(f"   Output sample: {output_data[0]}")
            
            return True
            
        except Exception as e:
            print(f"❌ Basic TFLite export failed: {e}")
        
        # Method 2: Try with concrete function
        print("\n🔄 Attempting concrete function approach...")
        try:
            input_shape = model.input_shape[1:]  # Remove batch dimension
            
            @tf.function
            def model_func(x):
                return model(x)
            
            concrete_func = model_func.get_concrete_function(
                tf.TensorSpec(shape=(1,) + input_shape, dtype=tf.float32)
            )
            
            converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
            tflite_model = converter.convert()
            
            output_path = output_dir / "parking_model_concrete.tflite"
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            size_mb = len(tflite_model) / (1024 * 1024)
            print(f"✅ Concrete function export successful!")
            print(f"   File: {output_path}")
            print(f"   Size: {size_mb:.2f} MB")
            
            return True
            
        except Exception as e:
            print(f"❌ Concrete function export failed: {e}")
        
        # Method 3: Try SavedModel approach
        print("\n🔄 Attempting SavedModel approach...")
        try:
            temp_savedmodel = "temp_savedmodel"
            
            # Save as SavedModel (Keras 3 compatible)
            if hasattr(model, 'export'):
                model.export(temp_savedmodel)
            else:
                # Fallback for older Keras versions
                tf.saved_model.save(model, temp_savedmodel)
            
            converter = tf.lite.TFLiteConverter.from_saved_model(temp_savedmodel)
            tflite_model = converter.convert()
            
            output_path = output_dir / "parking_model_savedmodel.tflite"
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            # Clean up
            import shutil
            if os.path.exists(temp_savedmodel):
                shutil.rmtree(temp_savedmodel)
            
            size_mb = len(tflite_model) / (1024 * 1024)
            print(f"✅ SavedModel export successful!")
            print(f"   File: {output_path}")
            print(f"   Size: {size_mb:.2f} MB")
            
            return True
            
        except Exception as e:
            print(f"❌ SavedModel export failed: {e}")
            # Clean up on failure
            import shutil
            if os.path.exists(temp_savedmodel):
                shutil.rmtree(temp_savedmodel)
        
        print("\n❌ All export methods failed")
        return False
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

if __name__ == "__main__":
    success = simple_export()
    if success:
        print("\n🎉 Export completed successfully!")
    else:
        print("\n💥 Export failed - check error messages above")
