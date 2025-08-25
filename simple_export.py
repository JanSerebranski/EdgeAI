#!/usr/bin/env python3
"""
Simple Model Export Script
"""

import tensorflow as tf
from pathlib import Path
import numpy as np
import os

def simple_export():
    print("🚀 Simple Model Export")
    print("=" * 30)
    
    # Load model
    model_path = "models/roi_final/best_model.keras"
    print(f"Loading model: {model_path}")
    
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"✅ Model loaded")
        print(f"Input shape: {model.input_shape}")
        print(f"Output shape: {model.output_shape}")
        
        # Create output directory
        output_dir = Path("models/exported")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to TFLite via SavedModel (optimized)
        print("Converting to TFLite via SavedModel...")
        
        # First save as SavedModel
        temp_savedmodel = "temp_savedmodel"
        model.save(temp_savedmodel, save_format='tf')
        
        # Then convert SavedModel to TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(temp_savedmodel)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        # Clean up temporary SavedModel
        import shutil
        if os.path.exists(temp_savedmodel):
            shutil.rmtree(temp_savedmodel)
        
        # Save TFLite
        tflite_path = output_dir / "parking_model_optimized.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = len(tflite_model) / (1024 * 1024)
        print(f"✅ TFLite exported: {tflite_path}")
        print(f"Size: {size_mb:.2f} MB")
        
        # Quick inference test
        print("Testing inference...")
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Test with dummy data
        input_shape = input_details[0]['shape']
        dummy_input = np.random.random(input_shape).astype(np.float32)
        
        interpreter.set_tensor(input_details[0]['index'], dummy_input)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"✅ Inference successful")
        print(f"Output shape: {output_data.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        return False

if __name__ == "__main__":
    success = simple_export()
    if success:
        print("\n🎉 Export completed!")
    else:
        print("\n💥 Export failed")
