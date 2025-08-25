#!/usr/bin/env python3
"""
Diagnostic script to identify training issues with ROI data.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from collections import Counter

def analyze_data_distribution():
    """Analyze the distribution and quality of ROI data."""
    print("🔍 Analyzing ROI Data Distribution")
    print("=" * 50)
    
    roi_data_dir = Path("../data/processed/roi_splits")
    splits = ['train', 'val', 'test']
    classes = ['empty', 'occupied']
    
    # Analyze file counts and sizes
    for split in splits:
        print(f"\n📊 {split.upper()} Split Analysis:")
        for cls in classes:
            cls_dir = roi_data_dir / split / cls
            if cls_dir.exists():
                files = list(cls_dir.glob("*.jpg"))
                print(f"  {cls}: {len(files)} images")
                
                # Analyze image sizes
                if files:
                    sizes = []
                    for img_file in files[:10]:  # Sample first 10
                        try:
                            img = Image.open(img_file)
                            sizes.append(img.size)
                        except Exception as e:
                            print(f"    Error reading {img_file}: {e}")
                    
                    if sizes:
                        unique_sizes = list(set(sizes))
                        print(f"    Image sizes (sample): {unique_sizes[:3]}")
                        
                        # Check for corrupted images
                        corrupted = 0
                        for img_file in files[:20]:  # Check more files
                            try:
                                img = Image.open(img_file)
                                img.verify()
                            except Exception:
                                corrupted += 1
                        
                        if corrupted > 0:
                            print(f"    ⚠️  Corrupted images found: {corrupted}/20 sampled")

def analyze_class_balance():
    """Analyze class balance across splits."""
    print("\n⚖️  Class Balance Analysis")
    print("=" * 50)
    
    roi_data_dir = Path("../data/processed/roi_splits")
    splits = ['train', 'val', 'test']
    
    balance_data = {}
    for split in splits:
        empty_count = len(list((roi_data_dir / split / 'empty').glob("*.jpg")))
        occupied_count = len(list((roi_data_dir / split / 'occupied').glob("*.jpg")))
        total = empty_count + occupied_count
        
        balance_data[split] = {
            'empty': empty_count,
            'occupied': occupied_count,
            'total': total,
            'empty_ratio': empty_count / total if total > 0 else 0
        }
        
        print(f"{split.upper()}:")
        print(f"  Empty: {empty_count} ({balance_data[split]['empty_ratio']:.1%})")
        print(f"  Occupied: {occupied_count} ({1-balance_data[split]['empty_ratio']:.1%})")
        print(f"  Total: {total}")
    
    # Check for extreme imbalance
    for split in splits:
        ratio = balance_data[split]['empty_ratio']
        if ratio < 0.2 or ratio > 0.8:
            print(f"⚠️  {split.upper()} has extreme class imbalance: {ratio:.1%} empty")
    
    return balance_data

def check_data_overlap():
    """Check for potential data leakage between splits."""
    print("\n🔍 Checking for Data Overlap")
    print("=" * 50)
    
    roi_data_dir = Path("../data/processed/roi_splits")
    
    # Get file names from each split
    train_files = set()
    val_files = set()
    test_files = set()
    
    for cls in ['empty', 'occupied']:
        train_files.update([f.name for f in (roi_data_dir / 'train' / cls).glob("*.jpg")])
        val_files.update([f.name for f in (roi_data_dir / 'val' / cls).glob("*.jpg")])
        test_files.update([f.name for f in (roi_data_dir / 'test' / cls).glob("*.jpg")])
    
    # Check overlaps
    train_val_overlap = train_files.intersection(val_files)
    train_test_overlap = train_files.intersection(test_files)
    val_test_overlap = val_files.intersection(test_files)
    
    print(f"Train files: {len(train_files)}")
    print(f"Val files: {len(val_files)}")
    print(f"Test files: {len(test_files)}")
    print(f"Train-Val overlap: {len(train_val_overlap)}")
    print(f"Train-Test overlap: {len(train_test_overlap)}")
    print(f"Val-Test overlap: {len(val_test_overlap)}")
    
    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("⚠️  Data leakage detected!")
        return True
    else:
        print("✅ No data leakage detected")
        return False

def analyze_image_quality():
    """Analyze image quality and characteristics."""
    print("\n🖼️  Image Quality Analysis")
    print("=" * 50)
    
    roi_data_dir = Path("../data/processed/roi_splits")
    
    # Sample images from each split and class
    for split in ['train', 'val']:
        for cls in ['empty', 'occupied']:
            cls_dir = roi_data_dir / split / cls
            if cls_dir.exists():
                files = list(cls_dir.glob("*.jpg"))[:5]  # Sample 5 images
                
                print(f"\n{split.upper()} - {cls.upper()}:")
                
                for img_file in files:
                    try:
                        img = cv2.imread(str(img_file))
                        if img is not None:
                            h, w, c = img.shape
                            mean_brightness = np.mean(img)
                            print(f"  {img_file.name}: {w}x{h}, brightness: {mean_brightness:.1f}")
                        else:
                            print(f"  {img_file.name}: Failed to load")
                    except Exception as e:
                        print(f"  {img_file.name}: Error - {e}")

def check_validation_consistency():
    """Check if validation data is consistent."""
    print("\n🔍 Validation Data Consistency Check")
    print("=" * 50)
    
    roi_data_dir = Path("../data/processed/roi_splits")
    val_dir = roi_data_dir / 'val'
    
    # Check if validation directory structure is correct
    empty_dir = val_dir / 'empty'
    occupied_dir = val_dir / 'occupied'
    
    print(f"Validation directory exists: {val_dir.exists()}")
    print(f"Empty subdirectory exists: {empty_dir.exists()}")
    print(f"Occupied subdirectory exists: {occupied_dir.exists()}")
    
    if empty_dir.exists() and occupied_dir.exists():
        empty_files = list(empty_dir.glob("*.jpg"))
        occupied_files = list(occupied_dir.glob("*.jpg"))
        
        print(f"Empty images: {len(empty_files)}")
        print(f"Occupied images: {len(occupied_files)}")
        
        # Check if files are readable
        readable_empty = 0
        readable_occupied = 0
        
        for f in empty_files[:10]:
            try:
                img = Image.open(f)
                img.verify()
                readable_empty += 1
            except:
                pass
        
        for f in occupied_files[:10]:
            try:
                img = Image.open(f)
                img.verify()
                readable_occupied += 1
            except:
                pass
        
        print(f"Readable empty (sample): {readable_empty}/10")
        print(f"Readable occupied (sample): {readable_occupied}/10")
        
        # Check for identical files
        if len(empty_files) > 0 and len(occupied_files) > 0:
            # Compare file sizes
            empty_sizes = [f.stat().st_size for f in empty_files[:20]]
            occupied_sizes = [f.stat().st_size for f in occupied_files[:20]]
            
            print(f"Empty file sizes (sample): {set(empty_sizes)}")
            print(f"Occupied file sizes (sample): {set(occupied_sizes)}")
            
            # Check if all files have same size (potential issue)
            if len(set(empty_sizes)) == 1:
                print("⚠️  All empty images have identical file size!")
            if len(set(occupied_sizes)) == 1:
                print("⚠️  All occupied images have identical file size!")

def main():
    """Run all diagnostic checks."""
    print("🚀 ROI Training Diagnostics")
    print("=" * 60)
    
    # Run all checks
    analyze_data_distribution()
    balance_data = analyze_class_balance()
    has_leakage = check_data_overlap()
    analyze_image_quality()
    check_validation_consistency()
    
    print("\n📋 Summary of Issues Found:")
    print("=" * 50)
    
    # Summarize findings
    issues = []
    
    # Check for extreme imbalance
    for split, data in balance_data.items():
        if data['empty_ratio'] < 0.2 or data['empty_ratio'] > 0.8:
            issues.append(f"Extreme class imbalance in {split}: {data['empty_ratio']:.1%} empty")
    
    if has_leakage:
        issues.append("Data leakage detected between splits")
    
    if not issues:
        print("✅ No obvious data issues detected")
        print("🤔 The problem might be:")
        print("  - Model architecture too complex for dataset")
        print("  - Learning rate too high")
        print("  - Insufficient regularization")
        print("  - Poor quality of ROI crops")
    else:
        for issue in issues:
            print(f"❌ {issue}")
    
    print("\n💡 Recommendations:")
    print("  1. Try even simpler model architecture")
    print("  2. Use lower learning rate (1e-5)")
    print("  3. Add more aggressive dropout (0.7-0.8)")
    print("  4. Use smaller batch size (16)")
    print("  5. Check ROI crop quality manually")

if __name__ == "__main__":
    main()
