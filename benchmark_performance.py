#!/usr/bin/env python3
"""
Performance Benchmark Script for Edge Models

Tests latency and throughput of exported models to validate
edge deployment requirements (<50ms P95 latency).
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

class ModelBenchmark:
    """Benchmark exported models for edge deployment."""
    
    def __init__(self):
        """Initialize the benchmark."""
        self.results = defaultdict(dict)
        
    def load_tflite_model(self, model_path):
        """Load TensorFlow Lite model."""
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        return interpreter, input_details, output_details
    
    def load_keras_model(self, model_path):
        """Load Keras model."""
        model = tf.keras.models.load_model(str(model_path))
        return model
    
    def benchmark_tflite_model(self, model_path, num_runs=100, warmup_runs=10):
        """Benchmark TensorFlow Lite model."""
        print(f"🔄 Benchmarking TFLite model: {model_path.name}")
        
        # Load model
        interpreter, input_details, output_details = self.load_tflite_model(model_path)
        
        # Get input shape
        input_shape = input_details[0]['shape']
        print(f"  📏 Input shape: {input_shape}")
        
        # Create dummy input
        dummy_input = np.random.random(input_shape).astype(np.float32)
        
        # Warmup runs
        print(f"  🔥 Warming up ({warmup_runs} runs)...")
        for _ in range(warmup_runs):
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
        
        # Benchmark runs
        print(f"  ⏱️  Running benchmark ({num_runs} runs)...")
        latencies = []
        
        for i in range(num_runs):
            start_time = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]['index'])
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            
            if (i + 1) % 20 == 0:
                print(f"    Progress: {i + 1}/{num_runs}")
        
        # Calculate statistics
        latencies = np.array(latencies)
        stats = {
            'model_path': str(model_path),
            'model_type': 'tflite',
            'model_size_mb': model_path.stat().st_size / (1024 * 1024),
            'input_shape': input_shape.tolist(),
            'output_shape': output.shape,
            'num_runs': num_runs,
            'mean_ms': float(np.mean(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p50_ms': float(np.percentile(latencies, 50)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'latencies': latencies.tolist()
        }
        
        return stats
    
    def benchmark_keras_model(self, model_path, num_runs=100, warmup_runs=10):
        """Benchmark Keras model."""
        print(f"🔄 Benchmarking Keras model: {model_path.name}")
        
        # Load model
        model = self.load_keras_model(model_path)
        
        # Get input shape
        input_shape = model.input_shape
        print(f"  📏 Input shape: {input_shape}")
        
        # Create dummy input
        dummy_input = np.random.random(input_shape).astype(np.float32)
        
        # Warmup runs
        print(f"  🔥 Warming up ({warmup_runs} runs)...")
        for _ in range(warmup_runs):
            _ = model.predict(dummy_input, verbose=0)
        
        # Benchmark runs
        print(f"  ⏱️  Running benchmark ({num_runs} runs)...")
        latencies = []
        
        for i in range(num_runs):
            start_time = time.perf_counter()
            output = model.predict(dummy_input, verbose=0)
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            
            if (i + 1) % 20 == 0:
                print(f"    Progress: {i + 1}/{num_runs}")
        
        # Calculate statistics
        latencies = np.array(latencies)
        stats = {
            'model_path': str(model_path),
            'model_type': 'keras',
            'model_size_mb': model_path.stat().st_size / (1024 * 1024),
            'input_shape': list(input_shape),
            'output_shape': output.shape,
            'num_runs': num_runs,
            'mean_ms': float(np.mean(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p50_ms': float(np.percentile(latencies, 50)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'latencies': latencies.tolist()
        }
        
        return stats
    
    def benchmark_all_models(self, models_dir="models/exported", num_runs=100):
        """Benchmark all available models."""
        print("🚀 Edge Model Performance Benchmark")
        print("=" * 60)
        
        models_dir = Path(models_dir)
        if not models_dir.exists():
            print(f"❌ Models directory not found: {models_dir}")
            return
        
        # Find all model files
        model_files = []
        for pattern in ["*.tflite", "*.h5", "*.keras"]:
            model_files.extend(models_dir.glob(pattern))
        
        if not model_files:
            print(f"❌ No model files found in {models_dir}")
            return
        
        print(f"📁 Found {len(model_files)} model files:")
        for model_file in model_files:
            size_mb = model_file.stat().st_size / (1024 * 1024)
            print(f"  📄 {model_file.name} ({size_mb:.2f} MB)")
        
        # Benchmark each model
        all_results = []
        
        for model_file in model_files:
            try:
                if model_file.suffix == '.tflite':
                    stats = self.benchmark_tflite_model(model_file, num_runs)
                elif model_file.suffix in ['.h5', '.keras']:
                    stats = self.benchmark_keras_model(model_file, num_runs)
                else:
                    print(f"⚠️  Skipping unsupported format: {model_file}")
                    continue
                
                all_results.append(stats)
                
                # Print results
                print(f"  ✅ Results:")
                print(f"    Mean latency: {stats['mean_ms']:.2f}ms")
                print(f"    P50 latency:  {stats['p50_ms']:.2f}ms")
                print(f"    P95 latency:  {stats['p95_ms']:.2f}ms")
                print(f"    P99 latency:  {stats['p99_ms']:.2f}ms")
                print(f"    Model size:   {stats['model_size_mb']:.2f}MB")
                
                # Check requirements
                p95_ok = stats['p95_ms'] < 50
                size_ok = stats['model_size_mb'] < 20
                print(f"    Requirements: P95<50ms {'✅' if p95_ok else '❌'}, Size<20MB {'✅' if size_ok else '❌'}")
                print()
                
            except Exception as e:
                print(f"❌ Failed to benchmark {model_file}: {e}")
                print()
        
        # Save results
        self.save_results(all_results)
        
        # Generate comparison report
        self.generate_comparison_report(all_results)
        
        return all_results
    
    def save_results(self, results, output_path="reports/performance_benchmark.json"):
        """Save benchmark results to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare results for JSON serialization
        json_results = []
        for result in results:
            json_result = result.copy()
            # Convert numpy arrays to lists
            if 'latencies' in json_result:
                json_result['latencies'] = json_result['latencies']
            json_results.append(json_result)
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"💾 Results saved to: {output_path}")
    
    def generate_comparison_report(self, results):
        """Generate a comparison report."""
        if not results:
            return
        
        report_path = Path("reports/performance_comparison.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = f"""# Edge Model Performance Comparison

Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Summary

This report compares the performance of different exported model formats for edge deployment.

## Requirements
- **Latency Target:** P95 < 50ms
- **Model Size Target:** < 20MB

## Results

| Model | Type | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | P95 Target | Size Target |
|-------|------|-----------|-----------|----------|----------|----------|------------|-------------|
"""
        
        for result in results:
            model_name = Path(result['model_path']).name
            p95_status = "✅" if result['p95_ms'] < 50 else "❌"
            size_status = "✅" if result['model_size_mb'] < 20 else "❌"
            
            report += f"| {model_name} | {result['model_type'].upper()} | {result['model_size_mb']:.2f} | {result['mean_ms']:.2f} | {result['p50_ms']:.2f} | {result['p95_ms']:.2f} | {result['p99_ms']:.2f} | {p95_status} | {size_status} |\n"
        
        # Find best models
        best_latency = min(results, key=lambda x: x['p95_ms'])
        best_size = min(results, key=lambda x: x['model_size_mb'])
        
        report += f"""

## Analysis

### Best Performance (P95 Latency)
- **Model:** {Path(best_latency['model_path']).name}
- **P95 Latency:** {best_latency['p95_ms']:.2f}ms
- **Model Size:** {best_latency['model_size_mb']:.2f}MB

### Smallest Model
- **Model:** {Path(best_size['model_path']).name}
- **Model Size:** {best_size['model_size_mb']:.2f}MB
- **P95 Latency:** {best_size['p95_ms']:.2f}ms

### Recommendations

"""
        
        # Find compliant models
        compliant_models = [r for r in results if r['p95_ms'] < 50 and r['model_size_mb'] < 20]
        
        if compliant_models:
            best_compliant = min(compliant_models, key=lambda x: x['p95_ms'])
            report += f"""✅ **Recommended for Production:** {Path(best_compliant['model_path']).name}
- Meets both latency (<50ms P95) and size (<20MB) requirements
- P95 Latency: {best_compliant['p95_ms']:.2f}ms
- Model Size: {best_compliant['model_size_mb']:.2f}MB

"""
        else:
            report += "⚠️ **No models meet both requirements.** Consider further optimization.\n\n"
        
        report += """## Edge Deployment Readiness

### TensorFlow Lite Models
- Optimized for mobile and edge devices
- Smaller model sizes through quantization
- Lower inference latency

### Keras Models
- Full precision models
- Larger file sizes but potentially higher accuracy
- Good for development and testing

## Next Steps
1. Deploy recommended model to target hardware
2. Test on actual edge devices
3. Monitor performance in production environment
4. Consider further optimizations if needed
"""
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"📊 Comparison report saved to: {report_path}")

def main():
    """Main benchmark function."""
    benchmark = ModelBenchmark()
    
    # Run benchmarks
    results = benchmark.benchmark_all_models(num_runs=100)
    
    if results:
        print("\n🎯 Benchmark Summary:")
        print("=" * 60)
        
        for result in results:
            model_name = Path(result['model_path']).name
            p95_ok = "✅" if result['p95_ms'] < 50 else "❌"
            size_ok = "✅" if result['model_size_mb'] < 20 else "❌"
            
            print(f"📄 {model_name}:")
            print(f"  P95 Latency: {result['p95_ms']:.2f}ms {p95_ok}")
            print(f"  Model Size:  {result['model_size_mb']:.2f}MB {size_ok}")
        
        # Check if any model meets requirements
        compliant = [r for r in results if r['p95_ms'] < 50 and r['model_size_mb'] < 20]
        
        print(f"\n🏆 Edge Deployment Status:")
        print(f"  Models tested: {len(results)}")
        print(f"  Requirements met: {len(compliant)}/{len(results)}")
        
        if compliant:
            best = min(compliant, key=lambda x: x['p95_ms'])
            print(f"  🥇 Best model: {Path(best['model_path']).name}")
            print(f"     P95: {best['p95_ms']:.2f}ms, Size: {best['model_size_mb']:.2f}MB")
        
        print(f"\n📊 Detailed results: reports/performance_benchmark.json")
        print(f"📋 Comparison report: reports/performance_comparison.md")

if __name__ == "__main__":
    main()
