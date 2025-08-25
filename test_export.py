#!/usr/bin/env python3
"""
Quick test script to export the ROI model to TFLite
"""

import tensorflow as tf
from pathlib import Path
import numpy as np

def main():
    print("🚀 Testing Model Export")
    print("=" * 40)
    
    # Check if model exists
    model_path = Path("models/roi_final/best_model.keras")
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    try:
        # Load model
        print("📂 Loading model...")
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded successfully")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        
        # Create output directory
        output_dir = Path("models/exported")
        output_dir.mkdir(exist_ok=True)
        
        # Export to TFLite (unquantized first)
        print("\n🔄 Converting to TFLite...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        
        # Save TFLite model
        tflite_path = output_dir / "parking_model.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        model_size = len(tflite_model) / (1024 * 1024)
        print(f"✅ TFLite model exported: {tflite_path}")
        print(f"   Size: {model_size:.2f} MB")
        
        # Quick benchmark
        print("\n⏱️  Quick benchmark...")
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        input_shape = input_details[0]['shape'][1:]
        
        # Test inference
        dummy_input = np.random.random((1,) + tuple(input_shape)).astype(np.float32)
        
        import time
        times = []
        for i in range(20):
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        times = np.array(times[5:])  # Skip first 5 for warm-up
        print(f"   Mean latency: {np.mean(times):.2f}ms")
        print(f"   P95 latency: {np.percentile(times, 95):.2f}ms")
        
        print("\n✅ Export test completed successfully!")
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
