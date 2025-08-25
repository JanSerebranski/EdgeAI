#!/usr/bin/env python3
"""
Working Model Export Solution

Uses SavedModel intermediate format to bypass .keras export issues
"""

import tensorflow as tf
from pathlib import Path
import numpy as np
import shutil
import os

def export_via_savedmodel():
    """Export model using SavedModel intermediate format to fix .keras issues."""
    print("🚀 Working Model Export Solution")
    print("=" * 50)
    
    # Load model
    model_path = Path("models/roi_final/best_model.keras")
    print(f"📂 Loading model: {model_path}")
    
    try:
        # Load with compile=False to avoid issues
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"✅ Model loaded successfully")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        
        # Create output directory
        output_dir = Path("models/exported")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Save as SavedModel (temporary)
        temp_savedmodel = "temp_savedmodel_export"
        print(f"\n🔄 Saving as SavedModel: {temp_savedmodel}")
        
        model.save(temp_savedmodel, save_format='tf')
        print("✅ SavedModel created successfully")
        
        # Step 2: Convert SavedModel to TFLite (basic)
        print("\n🔄 Converting to TFLite (basic)...")
        converter = tf.lite.TFLiteConverter.from_saved_model(temp_savedmodel)
        tflite_model = converter.convert()
        
        # Save basic TFLite
        tflite_basic_path = output_dir / "parking_model_basic.tflite"
        with open(tflite_basic_path, 'wb') as f:
            f.write(tflite_model)
        
        basic_size = len(tflite_model) / (1024 * 1024)
        print(f"✅ Basic TFLite exported: {tflite_basic_path}")
        print(f"   Size: {basic_size:.2f} MB")
        
        # Step 3: Convert SavedModel to TFLite (optimized)
        print("\n🔄 Converting to TFLite (optimized)...")
        converter = tf.lite.TFLiteConverter.from_saved_model(temp_savedmodel)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_opt_model = converter.convert()
        
        # Save optimized TFLite
        tflite_opt_path = output_dir / "parking_model_optimized.tflite"
        with open(tflite_opt_path, 'wb') as f:
            f.write(tflite_opt_model)
        
        opt_size = len(tflite_opt_model) / (1024 * 1024)
        print(f"✅ Optimized TFLite exported: {tflite_opt_path}")
        print(f"   Size: {opt_size:.2f} MB")
        
        # Step 4: Test inference
        print("\n⏱️  Testing inference...")
        interpreter = tf.lite.Interpreter(model_path=str(tflite_basic_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        input_shape = input_details[0]['shape'][1:]
        dummy_input = np.random.random((1,) + tuple(input_shape)).astype(np.float32)
        
        # Benchmark
        import time
        times = []
        for i in range(20):
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        times = np.array(times[5:])  # Skip first 5 for warm-up
        mean_time = np.mean(times)
        p95_time = np.percentile(times, 95)
        
        output_data = interpreter.get_tensor(output_details[0]['index'])
        print(f"✅ Inference test successful")
        print(f"   Output shape: {output_data.shape}")
        print(f"   Output range: [{np.min(output_data):.3f}, {np.max(output_data):.3f}]")
        print(f"   Mean latency: {mean_time:.2f}ms")
        print(f"   P95 latency: {p95_time:.2f}ms")
        
        # Step 5: Clean up temporary SavedModel
        print(f"\n🧹 Cleaning up temporary files...")
        if os.path.exists(temp_savedmodel):
            shutil.rmtree(temp_savedmodel)
        print("✅ Cleanup completed")
        
        # Step 6: Create summary
        print(f"\n📋 Export Summary:")
        print(f"✅ Basic TFLite: {basic_size:.2f} MB")
        print(f"✅ Optimized TFLite: {opt_size:.2f} MB")
        print(f"⏱️  Latency: {mean_time:.2f}ms (mean), {p95_time:.2f}ms (P95)")
        
        # Check requirements
        size_ok = opt_size <= 20
        latency_ok = p95_time <= 50
        
        print(f"\n🎯 Edge Deployment Readiness:")
        print(f"   Size requirement (≤20MB): {'✅' if size_ok else '❌'}")
        print(f"   Latency requirement (≤50ms P95): {'✅' if latency_ok else '❌'}")
        
        if size_ok and latency_ok:
            print(f"\n🎉 Model is ready for edge deployment!")
        else:
            print(f"\n⚠️  Model may need further optimization")
        
        return True
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        import traceback
        traceback.print_exc()
        
        # Clean up on failure
        if os.path.exists("temp_savedmodel_export"):
            shutil.rmtree("temp_savedmodel_export")
        
        return False

if __name__ == "__main__":
    success = export_via_savedmodel()
    if success:
        print("\n🎉 Export solution working!")
    else:
        print("\n💥 Export still needs debugging")
