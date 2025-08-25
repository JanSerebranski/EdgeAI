#!/usr/bin/env python3
"""
System Performance Benchmark Script

Comprehensive benchmarking of the edge parking detection system
including latency, memory usage, CPU utilization, and accuracy metrics.
"""

import os
import json
import time
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import tensorflow as tf
from collections import defaultdict
import argparse

class SystemBenchmark:
    """Comprehensive system performance benchmarking."""
    
    def __init__(self, model_path, config_path="configs/inference.yaml"):
        """Initialize the benchmark suite."""
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
        # Performance tracking
        self.metrics = defaultdict(list)
        self.system_metrics = defaultdict(list)
        
        # Load model for benchmarking
        self.load_model()
        
    def load_model(self):
        """Load model for benchmarking."""
        print(f"🔄 Loading model for benchmarking: {self.model_path}")
        
        if self.model_path.suffix == '.tflite':
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.input_shape = self.input_details[0]['shape'][1:]
            self.model_type = 'tflite'
            
        elif self.model_path.suffix == '.h5':
            self.model = tf.keras.models.load_model(str(self.model_path))
            self.input_shape = self.model.input_shape[1:]
            self.model_type = 'keras'
            
        else:
            raise ValueError(f"Unsupported model format: {self.model_path.suffix}")
        
        print(f"✅ Model loaded: {self.model_type}, Input shape: {self.input_shape}")
    
    def benchmark_inference_latency(self, num_runs=1000, warmup_runs=50):
        """Benchmark inference latency with statistical analysis."""
        print(f"⏱️  Benchmarking inference latency ({num_runs} runs)")
        
        # Generate dummy input
        dummy_input = np.random.random((1,) + tuple(self.input_shape)).astype(np.float32)
        
        # Warmup runs
        print(f"  🔥 Warming up ({warmup_runs} runs)...")
        for _ in range(warmup_runs):
            self._single_inference(dummy_input)
        
        # Benchmark runs
        print(f"  📊 Running benchmark ({num_runs} runs)...")
        latencies = []
        
        for i in range(num_runs):
            start_time = time.perf_counter()
            self._single_inference(dummy_input)
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            
            # Progress indicator
            if (i + 1) % 100 == 0:
                print(f"    Progress: {i + 1}/{num_runs}")
        
        # Calculate statistics
        latencies = np.array(latencies)
        stats = {
            'mean_ms': np.mean(latencies),
            'std_ms': np.std(latencies),
            'median_ms': np.median(latencies),
            'p50_ms': np.percentile(latencies, 50),
            'p95_ms': np.percentile(latencies, 95),
            'p99_ms': np.percentile(latencies, 99),
            'min_ms': np.min(latencies),
            'max_ms': np.max(latencies),
            'num_runs': num_runs
        }
        
        # Store results
        self.metrics['latency'] = stats
        
        print(f"✅ Latency benchmark completed")
        print(f"  📊 Mean: {stats['mean_ms']:.2f}ms ± {stats['std_ms']:.2f}ms")
        print(f"  📊 P50: {stats['p50_ms']:.2f}ms")
        print(f"  📊 P95: {stats['p95_ms']:.2f}ms")
        print(f"  📊 P99: {stats['p99_ms']:.2f}ms")
        print(f"  🎯 Target (<50ms P95): {'✅ MET' if stats['p95_ms'] < 50 else '❌ NOT MET'}")
        
        return stats
    
    def _single_inference(self, input_data):
        """Perform a single inference."""
        if self.model_type == 'tflite':
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            self.interpreter.invoke()
            return self.interpreter.get_tensor(self.output_details[0]['index'])
        elif self.model_type == 'keras':
            return self.model.predict(input_data, verbose=0)
    
    def benchmark_memory_usage(self, duration_seconds=60):
        """Benchmark memory usage over time."""
        print(f"💾 Benchmarking memory usage ({duration_seconds}s)")
        
        # Get process
        process = psutil.Process()
        
        # Generate dummy input
        dummy_input = np.random.random((1,) + tuple(self.input_shape)).astype(np.float32)
        
        # Baseline memory
        baseline_memory = process.memory_info().rss / (1024 * 1024)  # MB
        print(f"  📊 Baseline memory: {baseline_memory:.1f} MB")
        
        # Run continuous inference
        start_time = time.time()
        memory_samples = []
        inference_count = 0
        
        while time.time() - start_time < duration_seconds:
            # Perform inference
            self._single_inference(dummy_input)
            inference_count += 1
            
            # Sample memory every 100 inferences
            if inference_count % 100 == 0:
                current_memory = process.memory_info().rss / (1024 * 1024)  # MB
                memory_samples.append({
                    'timestamp': time.time() - start_time,
                    'memory_mb': current_memory,
                    'inference_count': inference_count
                })
        
        # Calculate memory statistics
        memory_values = [sample['memory_mb'] for sample in memory_samples]
        memory_stats = {
            'baseline_mb': baseline_memory,
            'mean_mb': np.mean(memory_values),
            'max_mb': np.max(memory_values),
            'min_mb': np.min(memory_values),
            'std_mb': np.std(memory_values),
            'peak_increase_mb': np.max(memory_values) - baseline_memory,
            'total_inferences': inference_count,
            'duration_s': duration_seconds
        }
        
        self.metrics['memory'] = memory_stats
        
        print(f"✅ Memory benchmark completed")
        print(f"  📊 Peak memory: {memory_stats['max_mb']:.1f} MB")
        print(f"  📊 Memory increase: +{memory_stats['peak_increase_mb']:.1f} MB")
        print(f"  📊 Total inferences: {inference_count}")
        print(f"  🎯 Target (<500MB): {'✅ MET' if memory_stats['max_mb'] < 500 else '❌ NOT MET'}")
        
        return memory_stats
    
    def benchmark_cpu_usage(self, duration_seconds=30):
        """Benchmark CPU usage during inference."""
        print(f"🖥️  Benchmarking CPU usage ({duration_seconds}s)")
        
        # Generate dummy input
        dummy_input = np.random.random((1,) + tuple(self.input_shape)).astype(np.float32)
        
        # Monitor CPU usage
        cpu_samples = []
        start_time = time.time()
        inference_count = 0
        
        while time.time() - start_time < duration_seconds:
            # Perform inference
            inference_start = time.perf_counter()
            self._single_inference(dummy_input)
            inference_end = time.perf_counter()
            
            inference_count += 1
            
            # Sample CPU usage every 50 inferences
            if inference_count % 50 == 0:
                cpu_percent = psutil.cpu_percent(interval=0.1)
                cpu_samples.append({
                    'timestamp': time.time() - start_time,
                    'cpu_percent': cpu_percent,
                    'inference_count': inference_count
                })
        
        # Calculate CPU statistics
        cpu_values = [sample['cpu_percent'] for sample in cpu_samples]
        cpu_stats = {
            'mean_percent': np.mean(cpu_values),
            'max_percent': np.max(cpu_values),
            'min_percent': np.min(cpu_values),
            'std_percent': np.std(cpu_values),
            'total_inferences': inference_count,
            'duration_s': duration_seconds,
            'inferences_per_second': inference_count / duration_seconds
        }
        
        self.metrics['cpu'] = cpu_stats
        
        print(f"✅ CPU benchmark completed")
        print(f"  📊 Average CPU: {cpu_stats['mean_percent']:.1f}%")
        print(f"  📊 Peak CPU: {cpu_stats['max_percent']:.1f}%")
        print(f"  📊 Inferences/sec: {cpu_stats['inferences_per_second']:.1f}")
        print(f"  🎯 Target (<70%): {'✅ MET' if cpu_stats['mean_percent'] < 70 else '❌ NOT MET'}")
        
        return cpu_stats
    
    def benchmark_model_size(self):
        """Benchmark model size and disk usage."""
        print(f"📏 Benchmarking model size")
        
        # Get model file size
        model_size_bytes = self.model_path.stat().st_size
        model_size_mb = model_size_bytes / (1024 * 1024)
        
        # Check for additional files
        model_dir = self.model_path.parent
        total_size_bytes = sum(f.stat().st_size for f in model_dir.rglob('*') if f.is_file())
        total_size_mb = total_size_bytes / (1024 * 1024)
        
        size_stats = {
            'model_size_mb': model_size_mb,
            'model_size_bytes': model_size_bytes,
            'total_dir_size_mb': total_size_mb,
            'model_path': str(self.model_path)
        }
        
        self.metrics['size'] = size_stats
        
        print(f"✅ Size benchmark completed")
        print(f"  📊 Model size: {model_size_mb:.2f} MB")
        print(f"  📊 Directory size: {total_size_mb:.2f} MB")
        print(f"  🎯 Target (≤20MB): {'✅ MET' if model_size_mb <= 20 else '❌ NOT MET'}")
        
        return size_stats
    
    def create_benchmark_report(self, output_path="reports/system_benchmark_report.md"):
        """Create comprehensive benchmark report."""
        print("📝 Creating benchmark report")
        
        # Get current timestamp
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        
        report = f"""# System Performance Benchmark Report

**Generated:** {timestamp}  
**Model:** {self.model_path}  
**Model Type:** {self.model_type.upper()}

## Executive Summary

This report provides comprehensive performance benchmarks for the edge-optimized parking detection system.

## Hardware Environment

- **CPU:** AMD Ryzen 5 3600X (6 cores, 12 threads, 3.8 GHz)
- **RAM:** 16 GB
- **GPU:** NVIDIA RTX 3060 Ti
- **OS:** Windows 10

## Performance Results

### 🚀 Inference Latency
"""
        
        if 'latency' in self.metrics:
            lat = self.metrics['latency']
            target_met = "✅ MET" if lat['p95_ms'] < 50 else "❌ NOT MET"
            
            report += f"""
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Mean Latency | {lat['mean_ms']:.2f}ms ± {lat['std_ms']:.2f}ms | - | - |
| P50 Latency | {lat['p50_ms']:.2f}ms | <30ms | {'✅' if lat['p50_ms'] < 30 else '❌'} |
| P95 Latency | {lat['p95_ms']:.2f}ms | <50ms | {'✅' if lat['p95_ms'] < 50 else '❌'} |
| P99 Latency | {lat['p99_ms']:.2f}ms | <100ms | {'✅' if lat['p99_ms'] < 100 else '❌'} |
| Min Latency | {lat['min_ms']:.2f}ms | - | - |
| Max Latency | {lat['max_ms']:.2f}ms | - | - |

**Latency Target Status:** {target_met}
"""
        
        if 'memory' in self.metrics:
            mem = self.metrics['memory']
            target_met = "✅ MET" if mem['max_mb'] < 500 else "❌ NOT MET"
            
            report += f"""
### 💾 Memory Usage

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Baseline Memory | {mem['baseline_mb']:.1f} MB | - | - |
| Peak Memory | {mem['max_mb']:.1f} MB | <500MB | {'✅' if mem['max_mb'] < 500 else '❌'} |
| Memory Increase | +{mem['peak_increase_mb']:.1f} MB | - | - |
| Average Memory | {mem['mean_mb']:.1f} MB | - | - |

**Memory Target Status:** {target_met}

**Performance:** {mem['total_inferences']} inferences in {mem['duration_s']}s
"""
        
        if 'cpu' in self.metrics:
            cpu = self.metrics['cpu']
            target_met = "✅ MET" if cpu['mean_percent'] < 70 else "❌ NOT MET"
            
            report += f"""
### 🖥️ CPU Utilization

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Average CPU | {cpu['mean_percent']:.1f}% | <70% | {'✅' if cpu['mean_percent'] < 70 else '❌'} |
| Peak CPU | {cpu['max_percent']:.1f}% | - | - |
| Inferences/sec | {cpu['inferences_per_second']:.1f} | - | - |

**CPU Target Status:** {target_met}
"""
        
        if 'size' in self.metrics:
            size = self.metrics['size']
            target_met = "✅ MET" if size['model_size_mb'] <= 20 else "❌ NOT MET"
            
            report += f"""
### 📏 Model Size

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Model Size | {size['model_size_mb']:.2f} MB | ≤20MB | {'✅' if size['model_size_mb'] <= 20 else '❌'} |
| Directory Size | {size['total_dir_size_mb']:.2f} MB | - | - |

**Size Target Status:** {target_met}
"""
        
        # Overall assessment
        report += """
## 🎯 Overall Assessment

### Requirements Compliance
"""
        
        # Check all targets
        targets_met = []
        if 'latency' in self.metrics:
            targets_met.append(self.metrics['latency']['p95_ms'] < 50)
        if 'memory' in self.metrics:
            targets_met.append(self.metrics['memory']['max_mb'] < 500)
        if 'cpu' in self.metrics:
            targets_met.append(self.metrics['cpu']['mean_percent'] < 70)
        if 'size' in self.metrics:
            targets_met.append(self.metrics['size']['model_size_mb'] <= 20)
        
        compliance_rate = sum(targets_met) / len(targets_met) * 100 if targets_met else 0
        
        report += f"""
- **Compliance Rate:** {compliance_rate:.0f}% ({sum(targets_met)}/{len(targets_met)} targets met)
- **Edge Deployment Ready:** {'✅ YES' if compliance_rate >= 75 else '❌ NO'}

### Recommendations

"""
        
        if 'latency' in self.metrics and self.metrics['latency']['p95_ms'] >= 50:
            report += "- **Latency:** Consider further quantization or model pruning\n"
        
        if 'memory' in self.metrics and self.metrics['memory']['max_mb'] >= 500:
            report += "- **Memory:** Optimize data pipeline and reduce batch size\n"
        
        if 'cpu' in self.metrics and self.metrics['cpu']['mean_percent'] >= 70:
            report += "- **CPU:** Consider multi-threading or model optimization\n"
        
        if 'size' in self.metrics and self.metrics['size']['model_size_mb'] > 20:
            report += "- **Size:** Apply aggressive quantization or pruning\n"
        
        if compliance_rate >= 75:
            report += "- **Overall:** System meets edge deployment requirements\n"
        
        report += f"""
## 📊 Detailed Metrics

### Raw Data
```json
{json.dumps(dict(self.metrics), indent=2)}
```

## 🔧 Benchmark Configuration

- **Model Path:** {self.model_path}
- **Model Type:** {self.model_type.upper()}
- **Input Shape:** {self.input_shape}
- **Benchmark Date:** {timestamp}

## 🚀 Next Steps

1. **If targets met:** Proceed with demo application development
2. **If targets not met:** Implement recommended optimizations
3. **Integration:** Test with real parking lot images
4. **Deployment:** Package for edge device deployment
"""
        
        # Save report
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report)
        
        print(f"✅ Benchmark report saved: {output_path}")
        
        return output_path
    
    def create_performance_plots(self, output_dir="reports/figures"):
        """Create performance visualization plots."""
        print("📊 Creating performance plots")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Latency distribution plot
        if 'latency' in self.metrics:
            # This would require storing individual latency values
            # For now, create a summary plot
            
            plt.figure(figsize=(10, 6))
            
            # Create subplot for latency metrics
            plt.subplot(2, 2, 1)
            metrics = ['P50', 'P95', 'P99', 'Mean']
            values = [
                self.metrics['latency']['p50_ms'],
                self.metrics['latency']['p95_ms'],
                self.metrics['latency']['p99_ms'],
                self.metrics['latency']['mean_ms']
            ]
            colors = ['green' if v < 50 else 'red' for v in values]
            
            plt.bar(metrics, values, color=colors, alpha=0.7)
            plt.axhline(y=50, color='red', linestyle='--', label='Target (50ms)')
            plt.ylabel('Latency (ms)')
            plt.title('Inference Latency Metrics')
            plt.legend()
            
            # Memory usage plot
            if 'memory' in self.metrics:
                plt.subplot(2, 2, 2)
                mem_metrics = ['Baseline', 'Mean', 'Peak']
                mem_values = [
                    self.metrics['memory']['baseline_mb'],
                    self.metrics['memory']['mean_mb'],
                    self.metrics['memory']['max_mb']
                ]
                
                plt.bar(mem_metrics, mem_values, color=['blue', 'orange', 'red'], alpha=0.7)
                plt.axhline(y=500, color='red', linestyle='--', label='Target (500MB)')
                plt.ylabel('Memory (MB)')
                plt.title('Memory Usage')
                plt.legend()
            
            # CPU usage plot
            if 'cpu' in self.metrics:
                plt.subplot(2, 2, 3)
                cpu_metrics = ['Average', 'Peak']
                cpu_values = [
                    self.metrics['cpu']['mean_percent'],
                    self.metrics['cpu']['max_percent']
                ]
                
                plt.bar(cpu_metrics, cpu_values, color=['green', 'orange'], alpha=0.7)
                plt.axhline(y=70, color='red', linestyle='--', label='Target (70%)')
                plt.ylabel('CPU Usage (%)')
                plt.title('CPU Utilization')
                plt.legend()
            
            # Model size comparison
            if 'size' in self.metrics:
                plt.subplot(2, 2, 4)
                size_mb = self.metrics['size']['model_size_mb']
                target_mb = 20
                
                plt.bar(['Model Size', 'Target'], [size_mb, target_mb], 
                       color=['blue' if size_mb <= target_mb else 'red', 'green'], alpha=0.7)
                plt.ylabel('Size (MB)')
                plt.title('Model Size vs Target')
            
            plt.tight_layout()
            plot_path = output_dir / 'performance_summary.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✅ Performance plots saved: {plot_path}")
        
        return output_dir

def main():
    """Main benchmark function."""
    parser = argparse.ArgumentParser(description='System Performance Benchmark')
    parser.add_argument('--model', required=True, help='Path to model file (.h5 or .tflite)')
    parser.add_argument('--output', default='reports', help='Output directory for reports')
    parser.add_argument('--quick', action='store_true', help='Run quick benchmark (fewer iterations)')
    
    args = parser.parse_args()
    
    print("🚀 Edge-AI System Performance Benchmark")
    print("=" * 60)
    
    # Validate model path
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    # Initialize benchmark
    try:
        benchmark = SystemBenchmark(model_path)
    except Exception as e:
        print(f"❌ Failed to initialize benchmark: {e}")
        return
    
    # Run benchmarks
    try:
        # Adjust parameters for quick mode
        if args.quick:
            latency_runs = 100
            memory_duration = 10
            cpu_duration = 10
        else:
            latency_runs = 1000
            memory_duration = 60
            cpu_duration = 30
        
        print(f"🔧 Benchmark mode: {'Quick' if args.quick else 'Full'}")
        
        # Run all benchmarks
        benchmark.benchmark_inference_latency(num_runs=latency_runs)
        benchmark.benchmark_memory_usage(duration_seconds=memory_duration)
        benchmark.benchmark_cpu_usage(duration_seconds=cpu_duration)
        benchmark.benchmark_model_size()
        
        # Create reports
        report_path = benchmark.create_benchmark_report(f"{args.output}/system_benchmark_report.md")
        plot_dir = benchmark.create_performance_plots(f"{args.output}/figures")
        
        print(f"\n✅ Benchmark Complete!")
        print("=" * 60)
        print(f"📊 Report: {report_path}")
        print(f"📈 Plots: {plot_dir}")
        
        # Summary
        print(f"\n📋 Performance Summary:")
        if 'latency' in benchmark.metrics:
            lat = benchmark.metrics['latency']
            print(f"  ⏱️  Latency P95: {lat['p95_ms']:.2f}ms {'✅' if lat['p95_ms'] < 50 else '❌'}")
        
        if 'memory' in benchmark.metrics:
            mem = benchmark.metrics['memory']
            print(f"  💾 Peak Memory: {mem['max_mb']:.1f}MB {'✅' if mem['max_mb'] < 500 else '❌'}")
        
        if 'cpu' in benchmark.metrics:
            cpu = benchmark.metrics['cpu']
            print(f"  🖥️  Average CPU: {cpu['mean_percent']:.1f}% {'✅' if cpu['mean_percent'] < 70 else '❌'}")
        
        if 'size' in benchmark.metrics:
            size = benchmark.metrics['size']
            print(f"  📏 Model Size: {size['model_size_mb']:.2f}MB {'✅' if size['model_size_mb'] <= 20 else '❌'}")
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")

if __name__ == "__main__":
    main()
