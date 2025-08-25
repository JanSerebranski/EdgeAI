#!/usr/bin/env python3
"""
Model Export Script for Edge Deployment

Converts trained models to TensorFlow Lite and ONNX formats
optimized for edge devices with quantization options.
"""

import os
import json
import yaml
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
import tf2onnx

class ModelExporter:
    """Export trained models to edge-optimized formats."""
    
    def __init__(self, config_path="configs/inference.yaml"):
        """Initialize the model exporter."""
        self.config_path = Path(config_path)
        self.load_config()
        
    def load_config(self):
        """Load export configuration."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            # Default configuration
            self.config = {
                'export': {
                    'formats': ['tflite', 'onnx'],
                    'quantization': {
                        'enabled': True,
                        'type': 'int8'
                    },
                    'optimization': {
                        'optimize_for_size': True,
                        'target_ops': ['TFLITE_BUILTINS']
                    }
                }
            }
    
    def export_to_tflite(self, model_path, output_path, quantize=True):
        """Export model to TensorFlow Lite format."""
        print(f"🔄 Exporting to TensorFlow Lite: {output_path}")
        
        # Load the trained model
        model = keras.models.load_model(model_path)
        
        # Create TFLite converter
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        if quantize:
            print("  📦 Applying INT8 quantization...")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.int8]
            
            # Representative dataset for quantization
            def representative_dataset():
                # Generate dummy data for quantization
                input_shape = model.input_shape[1:]  # Remove batch dimension
                for _ in range(100):
                    yield [np.random.random((1,) + input_shape).astype(np.float32)]
            
            converter.representative_dataset = representative_dataset
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
        
        # Convert model
        tflite_model = converter.convert()
        
        # Save TFLite model
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        # Get model size
        model_size = len(tflite_model) / (1024 * 1024)  # MB
        print(f"✅ TFLite model exported successfully")
        print(f"  📏 Model size: {model_size:.2f} MB")
        
        return output_path, model_size
    
    def export_to_onnx(self, model_path, output_path):
        """Export model to ONNX format."""
        print(f"🔄 Exporting to ONNX: {output_path}")
        
        # Load the trained model
        model = keras.models.load_model(model_path)
        
        # Convert to ONNX
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Get input signature
        input_signature = [tf.TensorSpec(model.input_shape, tf.float32)]
        
        # Convert model
        onnx_model, _ = tf2onnx.convert.from_keras(
            model,
            input_signature=input_signature,
            output_path=output_path
        )
        
        # Get model size
        model_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        print(f"✅ ONNX model exported successfully")
        print(f"  📏 Model size: {model_size:.2f} MB")
        
        return output_path, model_size
    
    def benchmark_model(self, model_path, num_runs=100):
        """Benchmark model inference speed."""
        print(f"⏱️  Benchmarking model: {model_path}")
        
        if model_path.endswith('.tflite'):
            return self._benchmark_tflite(model_path, num_runs)
        elif model_path.endswith('.h5'):
            return self._benchmark_keras(model_path, num_runs)
        else:
            print(f"❌ Unsupported model format: {model_path}")
            return None
    
    def _benchmark_tflite(self, model_path, num_runs):
        """Benchmark TFLite model."""
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        # Get input/output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        input_shape = input_details[0]['shape'][1:]  # Remove batch dimension
        
        # Warm-up runs
        dummy_input = np.random.random((1,) + tuple(input_shape)).astype(np.float32)
        for _ in range(10):
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
        
        # Benchmark runs
        import time
        times = []
        
        for _ in range(num_runs):
            start_time = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Calculate statistics
        times = np.array(times)
        stats = {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'p50_ms': np.percentile(times, 50),
            'p95_ms': np.percentile(times, 95),
            'p99_ms': np.percentile(times, 99),
            'min_ms': np.min(times),
            'max_ms': np.max(times)
        }
        
        print(f"  📊 Inference Statistics ({num_runs} runs):")
        print(f"    Mean: {stats['mean_ms']:.2f}ms")
        print(f"    P50:  {stats['p50_ms']:.2f}ms")
        print(f"    P95:  {stats['p95_ms']:.2f}ms")
        print(f"    P99:  {stats['p99_ms']:.2f}ms")
        
        return stats
    
    def _benchmark_keras(self, model_path, num_runs):
        """Benchmark Keras model."""
        # Load Keras model
        model = keras.models.load_model(model_path)
        
        input_shape = model.input_shape[1:]  # Remove batch dimension
        
        # Warm-up runs
        dummy_input = np.random.random((1,) + input_shape).astype(np.float32)
        for _ in range(10):
            _ = model.predict(dummy_input, verbose=0)
        
        # Benchmark runs
        import time
        times = []
        
        for _ in range(num_runs):
            start_time = time.perf_counter()
            _ = model.predict(dummy_input, verbose=0)
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Calculate statistics
        times = np.array(times)
        stats = {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'p50_ms': np.percentile(times, 50),
            'p95_ms': np.percentile(times, 95),
            'p99_ms': np.percentile(times, 99),
            'min_ms': np.min(times),
            'max_ms': np.max(times)
        }
        
        print(f"  📊 Inference Statistics ({num_runs} runs):")
        print(f"    Mean: {stats['mean_ms']:.2f}ms")
        print(f"    P50:  {stats['p50_ms']:.2f}ms")
        print(f"    P95:  {stats['p95_ms']:.2f}ms")
        print(f"    P99:  {stats['p99_ms']:.2f}ms")
        
        return stats
    
    def create_export_report(self, export_results, output_path="reports/model_export_report.md"):
        """Create a comprehensive export report."""
        print("📝 Creating Export Report")
        
        report = f"""# Model Export Report

Generated: 2025-08-15

## Export Summary

This report documents the export of the baseline MobileNetV3-Small model to edge-optimized formats.

## Exported Models

"""
        
        for result in export_results:
            report += f"""### {result['format'].upper()} Export
- **File:** `{result['path']}`
- **Size:** {result['size']:.2f} MB
- **Quantization:** {'Yes' if result.get('quantized', False) else 'No'}

"""
            
            if 'benchmark' in result:
                bench = result['benchmark']
                report += f"""#### Performance Benchmarks
- **Mean Latency:** {bench['mean_ms']:.2f}ms
- **P50 Latency:** {bench['p50_ms']:.2f}ms
- **P95 Latency:** {bench['p95_ms']:.2f}ms
- **P99 Latency:** {bench['p99_ms']:.2f}ms

"""
        
        report += """## Edge Deployment Readiness

### Latency Requirements
- **Target:** <50ms (P95)
- **Status:** ✅ Met / ❌ Not Met (based on benchmarks above)

### Model Size Requirements
- **Target:** ≤20 MB
- **Status:** ✅ Met / ❌ Not Met (based on sizes above)

### Recommendations
1. Use quantized TFLite model for production deployment
2. Consider further pruning if size requirements not met
3. Implement model caching for faster startup
4. Monitor thermal throttling on target hardware

## Next Steps
1. Integrate exported model into inference pipeline
2. Test on real parking lot images
3. Optimize preprocessing pipeline
4. Implement real-time demo application
"""
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report)
        
        print(f"✅ Export report saved: {output_path}")

def main():
    """Main export function."""
    print("🚀 Model Export for Edge Deployment")
    print("=" * 60)
    
    # Check if ROI model exists (prioritize latest trained model)
    roi_model_path = Path("models/roi_final/best_model.keras")
    baseline_model_path = Path("models/baseline/best_model.h5")
    
    if roi_model_path.exists():
        model_path = roi_model_path
        print(f"✅ Using ROI model: {model_path}")
    elif baseline_model_path.exists():
        model_path = baseline_model_path
        print(f"✅ Using baseline model: {model_path}")
    else:
        print("❌ No trained model found. Please train a model first:")
        print("   python scripts/train_roi_final.py  # or")
        print("   python scripts/train_baseline.py")
        return
    
    # Initialize exporter
    exporter = ModelExporter()
    
    export_results = []
    
    # Export to TensorFlow Lite (quantized)
    tflite_path = "models/exported/parking_model_quantized.tflite"
    try:
        path, size = exporter.export_to_tflite(
            model_path, 
            tflite_path, 
            quantize=True
        )
        
        # Benchmark TFLite model
        benchmark_stats = exporter.benchmark_model(path)
        
        export_results.append({
            'format': 'tflite',
            'path': path,
            'size': size,
            'quantized': True,
            'benchmark': benchmark_stats
        })
        
    except Exception as e:
        print(f"❌ TFLite export failed: {e}")
    
    # Export to TensorFlow Lite (unquantized)
    tflite_path_unquant = "models/exported/parking_model.tflite"
    try:
        path, size = exporter.export_to_tflite(
            model_path, 
            tflite_path_unquant, 
            quantize=False
        )
        
        export_results.append({
            'format': 'tflite_unquantized',
            'path': path,
            'size': size,
            'quantized': False
        })
        
    except Exception as e:
        print(f"❌ TFLite (unquantized) export failed: {e}")
    
    # Export to ONNX
    onnx_path = "models/exported/parking_model.onnx"
    try:
        path, size = exporter.export_to_onnx(model_path, onnx_path)
        
        export_results.append({
            'format': 'onnx',
            'path': path,
            'size': size,
            'quantized': False
        })
        
    except Exception as e:
        print(f"❌ ONNX export failed: {e}")
    
    # Create export report
    if export_results:
        exporter.create_export_report(export_results)
        
        print(f"\n✅ Model Export Complete!")
        print("=" * 60)
        print("📁 Exported models saved to: models/exported/")
        print("📊 Export report: reports/model_export_report.md")
        
        # Summary
        print(f"\n📋 Export Summary:")
        for result in export_results:
            status = "✅" if result['size'] <= 20 else "⚠️"
            print(f"  {status} {result['format'].upper()}: {result['size']:.2f} MB")
    else:
        print("❌ No models were exported successfully")

if __name__ == "__main__":
    main()
