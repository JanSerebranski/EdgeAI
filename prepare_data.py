#!/usr/bin/env python3
"""
PKLot Data Preparation Script

Prepares the PKLot dataset for training by creating proper data splits,
analyzing the data structure, and setting up the training pipeline.
"""

import os
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_pklot_structure():
    """Analyze the PKLot dataset structure."""
    print("🔍 Analyzing PKLot Dataset Structure")
    print("=" * 50)
    
    # Check if we're in the right directory
    data_dir = Path("../data/raw")
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        return None
    
    # Analyze splits
    splits = ['train', 'valid', 'test']
    structure = {}
    
    for split in splits:
        split_path = data_dir / split
        if split_path.exists():
            images = list(split_path.glob('*.jpg'))
            structure[split] = len(images)
            print(f"{split.upper():>8}: {len(images):>6} images")
        else:
            structure[split] = 0
            print(f"{split.upper():>8}: Directory not found")
    
    total = sum(structure.values())
    print(f"{'TOTAL':>8}: {total:>6} images")
    
    # Show percentages
    if total > 0:
        print("\nSplit Percentages:")
        for split, count in structure.items():
            percentage = (count / total) * 100
            print(f"{split.upper():>8}: {percentage:>5.1f}%")
    
    return structure

def sample_images_analysis(sample_size=20):
    """Analyze a sample of images to understand the data."""
    print(f"\n🖼️  Analyzing {sample_size} Sample Images")
    print("=" * 50)
    
    data_dir = Path("../data/raw")
    
    # Collect sample images from train split
    train_dir = data_dir / "train"
    if not train_dir.exists():
        print("❌ Train directory not found")
        return
    
    images = list(train_dir.glob('*.jpg'))[:sample_size]
    
    if not images:
        print("❌ No images found")
        return
    
    # Analyze image properties
    dimensions = []
    file_sizes = []
    
    print(f"Analyzing {len(images)} images...")
    
    for img_path in images:
        try:
            # Load image
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w, c = img.shape
                dimensions.append((w, h))
                
                # File size in KB
                file_size = img_path.stat().st_size / 1024
                file_sizes.append(file_size)
                
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    if dimensions:
        # Analyze dimensions
        width_height = pd.DataFrame(dimensions, columns=['width', 'height'])
        
        print(f"\nImage Properties:")
        print(f"  Dimensions: {width_height['width'].iloc[0]}x{width_height['height'].iloc[0]} px")
        print(f"  All images same size: {len(set(dimensions)) == 1}")
        print(f"  File size range: {min(file_sizes):.1f} - {max(file_sizes):.1f} KB")
        print(f"  Average file size: {np.mean(file_sizes):.1f} KB")
        
        return dimensions[0] if dimensions else None

def check_annotation_format():
    """Check what annotation format is used."""
    print(f"\n📋 Checking Annotation Format")
    print("=" * 50)
    
    data_dir = Path("../data/raw")
    
    # Look for different annotation file types
    annotation_types = {
        'YOLO (.txt)': list(data_dir.rglob('*.txt')),
        'COCO (.json)': list(data_dir.rglob('*.json')),
        'Pascal VOC (.xml)': list(data_dir.rglob('*.xml')),
        'CSV files': list(data_dir.rglob('*.csv'))
    }
    
    found_annotations = False
    for ann_type, files in annotation_types.items():
        if files:
            found_annotations = True
            print(f"✅ Found {len(files)} {ann_type} files")
            
            # Show first few files
            for f in files[:3]:
                print(f"   - {f.relative_to(data_dir)}")
            if len(files) > 3:
                print(f"   ... and {len(files) - 3} more")
        else:
            print(f"❌ No {ann_type} files found")
    
    if not found_annotations:
        print("\n⚠️  No standard annotation files found!")
        print("This might be a classification dataset where labels are in filenames or directories.")
    
    return found_annotations

def create_class_mapping():
    """Create class mapping for parking space occupancy."""
    print(f"\n🏷️  Creating Class Mapping")
    print("=" * 50)
    
    # For PKLot, we have binary classification: occupied vs empty
    class_mapping = {
        0: 'empty',
        1: 'occupied'
    }
    
    # Save class mapping
    output_dir = Path("../data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "classes.json", 'w') as f:
        json.dump(class_mapping, f, indent=2)
    
    print("Class mapping:")
    for idx, name in class_mapping.items():
        print(f"  {idx}: {name}")
    
    print(f"✅ Saved to: {output_dir / 'classes.json'}")
    return class_mapping

def create_data_summary():
    """Create a comprehensive data summary."""
    print(f"\n📊 Creating Data Summary")
    print("=" * 50)
    
    summary = {
        'dataset_name': 'PKLot',
        'description': 'Parking lot occupancy detection dataset',
        'task_type': 'object_detection',  # or 'classification' depending on how we use it
        'num_classes': 2,
        'classes': ['empty', 'occupied'],
        'image_format': 'jpg',
        'image_size': '640x640',  # From README
        'total_images': 12416,  # From README
        'license': 'CC BY 4.0',
        'source': 'Universidade Federal do Parana'
    }
    
    # Add structure analysis
    structure = analyze_pklot_structure()
    if structure:
        summary['splits'] = structure
        summary['actual_total'] = sum(structure.values())
    
    # Add image analysis
    img_dims = sample_images_analysis()
    if img_dims:
        summary['actual_image_size'] = f"{img_dims[0]}x{img_dims[1]}"
    
    # Check annotations
    has_annotations = check_annotation_format()
    summary['has_standard_annotations'] = has_annotations
    
    # Save summary
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "data_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✅ Data summary saved to: {output_dir / 'data_summary.json'}")
    return summary

def setup_training_structure():
    """Set up the directory structure for training."""
    print(f"\n📁 Setting up Training Structure")
    print("=" * 50)
    
    # Create processed data directories
    processed_dir = Path("../data/processed")
    dirs_to_create = [
        processed_dir / "images" / "train",
        processed_dir / "images" / "val", 
        processed_dir / "images" / "test",
        processed_dir / "labels" / "train",
        processed_dir / "labels" / "val",
        processed_dir / "labels" / "test"
    ]
    
    for dir_path in dirs_to_create:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {dir_path}")
    
    # Create data configuration file
    data_config = {
        'path': str(processed_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val', 
        'test': 'images/test',
        'nc': 2,  # number of classes
        'names': ['empty', 'occupied']
    }
    
    with open(processed_dir / "data.yaml", 'w') as f:
        import yaml
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"✅ Created data config: {processed_dir / 'data.yaml'}")

def create_next_steps_guide():
    """Create a guide for next steps."""
    print(f"\n🚀 Next Steps Guide")
    print("=" * 50)
    
    next_steps = """
# Next Steps for PKLot Dataset Processing

## Current Status ✅
- Dataset structure analyzed
- Data summary created
- Training directories set up

## Immediate Next Steps 🔄

### 1. Annotation Analysis
Since this is an object detection dataset with COCO format annotations,
we need to:
- Parse the annotation files to understand the label format
- Convert annotations to our training format (YOLO or keep COCO)
- Verify bounding box coordinates and class labels

### 2. Data Preprocessing Pipeline
- Implement image preprocessing (resize, normalize)
- Create data loaders for training
- Set up data augmentation pipeline
- Validate data integrity

### 3. ROI Definition (Optional)
- Define regions of interest for parking spaces
- Create ROI configuration files
- Implement ROI-based cropping if needed

### 4. Model Architecture Selection
- Choose between:
  - Object Detection: YOLO, SSD, or similar
  - Classification: Crop parking spaces and classify each
- Consider edge optimization requirements

## Commands to Run Next:
```bash
# 1. Analyze annotations in detail
python scripts/analyze_annotations.py

# 2. Create preprocessing pipeline  
python scripts/create_dataloader.py

# 3. Start baseline training
python scripts/train_baseline.py
```
"""
    
    with open("docs/next_steps.md", 'w') as f:
        f.write(next_steps)
    
    print("✅ Next steps guide created: docs/next_steps.md")
    
    print("\n📋 Immediate Actions:")
    print("1. Review the data summary in reports/data_summary.json")
    print("2. Examine annotation files to understand label format")
    print("3. Decide on model architecture (detection vs classification)")
    print("4. Implement data preprocessing pipeline")

def main():
    """Main data preparation function."""
    print("🚀 PKLot Data Preparation")
    print("=" * 60)
    
    # Perform comprehensive analysis
    summary = create_data_summary()
    
    # Create class mapping
    create_class_mapping()
    
    # Set up training structure
    setup_training_structure()
    
    # Create next steps guide
    create_next_steps_guide()
    
    print(f"\n✅ Data preparation complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
