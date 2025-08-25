#!/usr/bin/env python3
"""
PKLot Dataset Analysis Script

Analyzes the structure and content of the PKLot parking dataset.
"""

import os
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import pandas as pd

def analyze_dataset_structure(data_dir):
    """Analyze the basic structure of the dataset."""
    data_path = Path(data_dir)
    
    print("📊 PKLot Dataset Structure Analysis")
    print("=" * 50)
    
    structure = {}
    total_images = 0
    
    for split in ['train', 'valid', 'test']:
        split_path = data_path / split
        if split_path.exists():
            images = list(split_path.glob('*.jpg'))
            structure[split] = len(images)
            total_images += len(images)
            print(f"{split.upper():>8}: {len(images):>6} images")
        else:
            structure[split] = 0
            print(f"{split.upper():>8}: Directory not found")
    
    print(f"{'TOTAL':>8}: {total_images:>6} images")
    print()
    
    return structure

def analyze_image_properties(data_dir, sample_size=100):
    """Analyze image properties like dimensions, file sizes, etc."""
    print("🖼️  Image Properties Analysis")
    print("=" * 50)
    
    data_path = Path(data_dir)
    
    # Collect sample images from all splits
    all_images = []
    for split in ['train', 'valid', 'test']:
        split_path = data_path / split
        if split_path.exists():
            images = list(split_path.glob('*.jpg'))[:sample_size//3]
            all_images.extend(images)
    
    if not all_images:
        print("❌ No images found for analysis")
        return
    
    # Analyze properties
    dimensions = []
    file_sizes = []
    
    print(f"Analyzing {len(all_images)} sample images...")
    
    for img_path in all_images[:sample_size]:
        try:
            # Image dimensions
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w, c = img.shape
                dimensions.append((w, h))
            
            # File size
            file_sizes.append(img_path.stat().st_size / 1024)  # KB
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    if dimensions:
        dimensions_df = pd.DataFrame(dimensions, columns=['width', 'height'])
        
        print(f"Image Dimensions:")
        print(f"  Width:  {dimensions_df['width'].min()}-{dimensions_df['width'].max()} px (avg: {dimensions_df['width'].mean():.0f})")
        print(f"  Height: {dimensions_df['height'].min()}-{dimensions_df['height'].max()} px (avg: {dimensions_df['height'].mean():.0f})")
        print(f"  Most common: {Counter(dimensions).most_common(1)[0]}")
        
        print(f"File Sizes:")
        print(f"  Range: {min(file_sizes):.1f}-{max(file_sizes):.1f} KB")
        print(f"  Average: {np.mean(file_sizes):.1f} KB")
    
    print()
    return dimensions, file_sizes

def extract_labels_from_filenames(data_dir):
    """Extract parking space occupancy labels from filenames."""
    print("🏷️  Label Analysis")
    print("=" * 50)
    
    data_path = Path(data_dir)
    
    # PKLot dataset typically has labels in filename or separate annotation files
    # Let's analyze the filename patterns first
    
    label_stats = defaultdict(lambda: defaultdict(int))
    filename_patterns = defaultdict(int)
    
    for split in ['train', 'valid', 'test']:
        split_path = data_path / split
        if split_path.exists():
            for img_path in split_path.glob('*.jpg'):
                filename = img_path.stem
                
                # Count filename patterns
                if 'occupied' in filename.lower():
                    label_stats[split]['occupied'] += 1
                elif 'empty' in filename.lower() or 'free' in filename.lower():
                    label_stats[split]['free'] += 1
                else:
                    # Try to extract from PKLot naming convention
                    # PKLot files often have format: YYYY-MM-DD_HH_MM_SS_jpg.rf.hash.jpg
                    parts = filename.split('_')
                    if len(parts) >= 3:
                        filename_patterns[f"pattern_{len(parts)}_parts"] += 1
                    else:
                        filename_patterns["unknown_pattern"] += 1
    
    print("Label Distribution by Split:")
    for split in ['train', 'valid', 'test']:
        if split in label_stats:
            total = sum(label_stats[split].values())
            print(f"  {split.upper()}:")
            for label, count in label_stats[split].items():
                percentage = (count / total * 100) if total > 0 else 0
                print(f"    {label}: {count} ({percentage:.1f}%)")
    
    print("\nFilename Patterns:")
    for pattern, count in filename_patterns.items():
        print(f"  {pattern}: {count}")
    
    print()
    return label_stats

def check_for_annotations(data_dir):
    """Check for annotation files (YOLO, COCO, etc.)."""
    print("📋 Annotation Files Analysis")
    print("=" * 50)
    
    data_path = Path(data_dir)
    
    annotation_files = {
        'txt': list(data_path.rglob('*.txt')),
        'xml': list(data_path.rglob('*.xml')),
        'json': list(data_path.rglob('*.json')),
        'yaml': list(data_path.rglob('*.yaml')),
        'yml': list(data_path.rglob('*.yml'))
    }
    
    for ext, files in annotation_files.items():
        if files:
            print(f"Found {len(files)} .{ext} files:")
            for f in files[:5]:  # Show first 5
                print(f"  {f.relative_to(data_path)}")
            if len(files) > 5:
                print(f"  ... and {len(files) - 5} more")
        else:
            print(f"No .{ext} files found")
    
    print()
    return annotation_files

def read_readme_files(data_dir):
    """Read and display README files for dataset information."""
    print("📖 README Files Content")
    print("=" * 50)
    
    data_path = Path(data_dir)
    readme_files = list(data_path.glob('README*'))
    
    for readme_file in readme_files:
        print(f"\n--- {readme_file.name} ---")
        try:
            with open(readme_file, 'r', encoding='utf-8') as f:
                content = f.read()
                # Show first 500 characters
                print(content[:500])
                if len(content) > 500:
                    print("... (truncated)")
        except Exception as e:
            print(f"Error reading {readme_file}: {e}")
    
    print()

def create_dataset_summary(data_dir, output_file='reports/dataset_analysis.json'):
    """Create a comprehensive dataset summary."""
    print("💾 Creating Dataset Summary")
    print("=" * 50)
    
    summary = {
        'dataset_name': 'PKLot',
        'analysis_date': pd.Timestamp.now().isoformat(),
        'data_directory': str(data_dir)
    }
    
    # Structure analysis
    structure = analyze_dataset_structure(data_dir)
    summary['structure'] = structure
    
    # Image properties
    dimensions, file_sizes = analyze_image_properties(data_dir)
    if dimensions:
        summary['image_properties'] = {
            'sample_size': len(dimensions),
            'dimensions': {
                'width_range': [min(d[0] for d in dimensions), max(d[0] for d in dimensions)],
                'height_range': [min(d[1] for d in dimensions), max(d[1] for d in dimensions)],
                'most_common': Counter(dimensions).most_common(1)[0][0]
            },
            'file_sizes': {
                'min_kb': min(file_sizes),
                'max_kb': max(file_sizes),
                'avg_kb': np.mean(file_sizes)
            }
        }
    
    # Label analysis
    label_stats = extract_labels_from_filenames(data_dir)
    summary['labels'] = dict(label_stats)
    
    # Annotation files
    annotation_files = check_for_annotations(data_dir)
    summary['annotation_files'] = {k: len(v) for k, v in annotation_files.items()}
    
    # Save summary
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"✅ Dataset summary saved to: {output_path}")
    return summary

def main():
    """Main analysis function."""
    # Use relative path from project root
    data_dir = Path("../data/raw")
    
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        print("Please ensure the PKLot dataset is extracted to data/raw/")
        return
    
    print("🚀 Starting PKLot Dataset Analysis")
    print("=" * 50)
    print(f"Data directory: {data_dir.absolute()}")
    print()
    
    # Read README files first
    read_readme_files(data_dir)
    
    # Perform comprehensive analysis
    summary = create_dataset_summary(data_dir)
    
    print("\n🎯 Analysis Complete!")
    print("=" * 50)
    print("Next steps:")
    print("1. Review the dataset summary in reports/dataset_analysis.json")
    print("2. Create ROI definitions for parking spaces")
    print("3. Implement data preprocessing pipeline")
    print("4. Start baseline model training")

if __name__ == "__main__":
    main()
