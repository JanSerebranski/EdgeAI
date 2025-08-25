#!/usr/bin/env python3
"""
Quick Export Script with File Logging
"""

import tensorflow as tf
import numpy as np
from pathlib import Path
import time
import sys

def log_and_print(message):
    """Log message to both console and file."""
    print(message)
    with open("export_log.txt", "a", encoding="utf-8") as f:
        f.write(message + "\n")

def quick_export():
    # Clear log file
    with open("export_log.txt", "w", encoding="utf-8") as f:
        f.write("=== Model Export Log ===\n")
    
    log_and_print("🚀 Quick Model Export")
    log_and_print("=" * 30)
    
    # Try to load the best available model
    model_paths = [
        "models/roi_final/best_model.keras",
        "models/roi_improved/best_model.h5",
        "models/roi/best_roi_model.h5"
    ]
    
    model = None
    model_path = None
    
    for path in model_paths:
        try:
            log_and_print(f"Trying to load: {path}")
            model = tf.keras.models.load_model(path, compile=False)
            model_path = path
            log_and_print(f"✅ Successfully loaded: {path}")
            break
        except Exception as e:
            log_and_print(f"❌ Failed to load {path}: {str(e)}")
    
    if model is None:
        log_and_print("❌ No model could be loaded!")
        return False
    
    log_and_print(f"Model input shape: {model.input_shape}")
    log_and_print(f"Model output shape: {model.output_shape}")
    
    # Create output directory
    output_dir = Path("models/exported")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_and_print(f"Created output directory: {output_dir}")
    
    try:
        # Convert to TFLite via SavedModel (optimized)
        log_and_print("Converting to TFLite via SavedModel...")
        
        # First save as SavedModel
        temp_savedmodel = "temp_savedmodel"
        log_and_print(f"Saving as SavedModel: {temp_savedmodel}")
        model.save(temp_savedmodel, save_format='tf')
        
        # Then convert SavedModel to TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(temp_savedmodel)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        # Clean up temporary SavedModel
        import shutil
        if Path(temp_savedmodel).exists():
            shutil.rmtree(temp_savedmodel)
            log_and_print("Cleaned up temporary SavedModel")
        
        # Save TFLite
        tflite_path = output_dir / "parking_model_optimized.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = len(tflite_model) / (1024 * 1024)
        log_and_print(f"✅ TFLite exported: {tflite_path}")
        log_and_print(f"Size: {size_mb:.2f} MB")
        
        # Quick benchmark
        log_and_print("Running quick benchmark...")
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        input_shape = input_details[0]['shape']
        dummy_input = np.random.random(input_shape).astype(np.float32)
        
        # Warm up
        for _ in range(5):
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
        
        # Benchmark
        times = []
        for _ in range(20):
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        times = np.array(times)
        mean_time = np.mean(times)
        p95_time = np.percentile(times, 95)
        
        log_and_print(f"✅ Benchmark completed")
        log_and_print(f"Mean latency: {mean_time:.2f}ms")
        log_and_print(f"P95 latency: {p95_time:.2f}ms")
        
        # Check edge deployment readiness
        size_ok = size_mb <= 20.0
        latency_ok = p95_time <= 50.0
        
        log_and_print(f"\n🎯 Edge Deployment Readiness:")
        log_and_print(f"Size: {size_mb:.2f}MB ({'✅' if size_ok else '❌'} ≤20MB)")
        log_and_print(f"Latency: {p95_time:.2f}ms ({'✅' if latency_ok else '❌'} ≤50ms)")
        
        if size_ok and latency_ok:
            log_and_print("🎉 Model is READY for edge deployment!")
        else:
            log_and_print("⚠️ Model needs optimization")
        
        return True
        
    except Exception as e:
        log_and_print(f"❌ Export failed: {str(e)}")
        import traceback
        log_and_print(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = quick_export()
    if success:
        print("\n🎉 Export completed! Check export_log.txt for details.")
    else:
        print("\n💥 Export failed! Check export_log.txt for details.")
