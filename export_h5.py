#!/usr/bin/env python3
"""
Export H5 Model to TFLite
"""

import tensorflow as tf
from pathlib import Path
import numpy as np
import time

def export_h5_model():
    print("🚀 H5 Model Export to TFLite")
    print("=" * 35)
    
    # Try the H5 model from roi_improved
    model_path = "models/roi_improved/best_model.h5"
    print(f"Loading H5 model: {model_path}")
    
    try:
        # Load H5 model
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"✅ H5 Model loaded successfully")
        print(f"Input shape: {model.input_shape}")
        print(f"Output shape: {model.output_shape}")
        
        # Create output directory
        output_dir = Path("models/exported")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert directly to TFLite (basic)
        print("\n🔄 Converting to TFLite (basic)...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_basic = converter.convert()
        
        # Save basic TFLite
        basic_path = output_dir / "parking_model_basic.tflite"
        with open(basic_path, 'wb') as f:
            f.write(tflite_basic)
        
        basic_size = len(tflite_basic) / (1024 * 1024)
        print(f"✅ Basic TFLite: {basic_path}")
        print(f"   Size: {basic_size:.2f} MB")
        
        # Convert to TFLite (optimized)
        print("\n🔄 Converting to TFLite (optimized)...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_opt = converter.convert()
        
        # Save optimized TFLite
        opt_path = output_dir / "parking_model_optimized.tflite"
        with open(opt_path, 'wb') as f:
            f.write(tflite_opt)
        
        opt_size = len(tflite_opt) / (1024 * 1024)
        print(f"✅ Optimized TFLite: {opt_path}")
        print(f"   Size: {opt_size:.2f} MB")
        
        # Test inference and benchmark
        print("\n⏱️  Testing inference and benchmarking...")
        interpreter = tf.lite.Interpreter(model_path=str(opt_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Create dummy input
        input_shape = input_details[0]['shape']
        dummy_input = np.random.random(input_shape).astype(np.float32)
        
        # Benchmark inference
        times = []
        for i in range(25):  # 25 runs for better statistics
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
        
        # Skip first 5 runs for warm-up
        times = np.array(times[5:])
        mean_time = np.mean(times)
        p95_time = np.percentile(times, 95)
        p99_time = np.percentile(times, 99)
        
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"✅ Inference test successful")
        print(f"   Input shape: {input_shape}")
        print(f"   Output shape: {output_data.shape}")
        print(f"   Output range: [{np.min(output_data):.3f}, {np.max(output_data):.3f}]")
        
        print(f"\n📊 Performance Benchmarks:")
        print(f"   Mean latency: {mean_time:.2f}ms")
        print(f"   P95 latency: {p95_time:.2f}ms")
        print(f"   P99 latency: {p99_time:.2f}ms")
        
        # Edge deployment readiness check
        print(f"\n🎯 Edge Deployment Readiness:")
        size_ok = opt_size <= 20.0
        latency_ok = p95_time <= 50.0
        
        print(f"   Model size: {opt_size:.2f} MB ({'✅' if size_ok else '❌'} ≤20MB)")
        print(f"   P95 latency: {p95_time:.2f} ms ({'✅' if latency_ok else '❌'} ≤50ms)")
        
        if size_ok and latency_ok:
            print(f"\n🎉 Model is READY for edge deployment!")
        else:
            print(f"\n⚠️  Model needs optimization for edge deployment")
            if not size_ok:
                print(f"     - Consider further quantization to reduce size")
            if not latency_ok:
                print(f"     - Consider model pruning or architecture optimization")
        
        return True, {
            'basic_size_mb': basic_size,
            'optimized_size_mb': opt_size,
            'mean_latency_ms': mean_time,
            'p95_latency_ms': p95_time,
            'p99_latency_ms': p99_time,
            'edge_ready': size_ok and latency_ok
        }
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

if __name__ == "__main__":
    success, metrics = export_h5_model()
    if success:
        print(f"\n🎉 Export completed successfully!")
        print(f"📋 Summary: {metrics['optimized_size_mb']:.1f}MB, {metrics['p95_latency_ms']:.1f}ms P95")
    else:
        print(f"\n💥 Export failed")
