#!/usr/bin/env python3
"""
PKLot Dataset Download Script

Downloads and prepares the PKLot parking lot dataset for training.
Dataset: https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
import argparse
from tqdm import tqdm

def download_file(url, destination, chunk_size=8192):
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as file, tqdm(
        desc=destination.name,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                file.write(chunk)
                pbar.update(len(chunk))

def extract_zip(zip_path, extract_to):
    """Extract zip file with progress bar."""
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        members = zip_ref.infolist()
        for member in tqdm(members, desc="Extracting"):
            zip_ref.extract(member, extract_to)

def setup_directory_structure(data_dir):
    """Create necessary directory structure."""
    directories = [
        data_dir / "raw",
        data_dir / "processed", 
        data_dir / "splits",
        data_dir / "rois"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")

def main():
    parser = argparse.ArgumentParser(description="Download PKLot dataset")
    parser.add_argument(
        "--data-dir", 
        type=Path, 
        default=Path("data"),
        help="Directory to store dataset (default: data)"
    )
    parser.add_argument(
        "--kaggle-download",
        action="store_true",
        help="Use Kaggle API for download (requires kaggle credentials)"
    )
    
    args = parser.parse_args()
    
    # Setup directories
    setup_directory_structure(args.data_dir)
    
    raw_data_dir = args.data_dir / "raw"
    
    if args.kaggle_download:
        try:
            import kaggle
            print("Downloading PKLot dataset from Kaggle...")
            kaggle.api.dataset_download_files(
                'ammarnassanalhajali/pklot-dataset',
                path=str(raw_data_dir),
                unzip=True
            )
            print("✅ Dataset downloaded successfully via Kaggle API")
        except ImportError:
            print("❌ Kaggle package not installed. Install with: pip install kaggle")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Error downloading from Kaggle: {e}")
            print("Make sure you have configured Kaggle API credentials")
            sys.exit(1)
    else:
        print("📋 Manual download instructions:")
        print("1. Go to: https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset")
        print("2. Click 'Download' to get the zip file")
        print(f"3. Extract the contents to: {raw_data_dir.absolute()}")
        print("4. Run this script again to verify the setup")
        
        # Check if data already exists
        pklot_dir = raw_data_dir / "PKLot"
        if pklot_dir.exists():
            print("✅ PKLot dataset found!")
        else:
            print("⚠️  PKLot dataset not found. Please download manually.")
            return
    
    # Verify dataset structure
    pklot_dir = raw_data_dir / "PKLot"
    if pklot_dir.exists():
        print("\n📊 Dataset structure:")
        for item in pklot_dir.iterdir():
            if item.is_dir():
                count = len(list(item.rglob("*.jpg")))
                print(f"  {item.name}: {count} images")
        
        # Create sample ROI file
        create_sample_roi_config(args.data_dir)
        
        print("\n✅ Dataset setup complete!")
        print(f"📁 Data location: {raw_data_dir.absolute()}")
        print("🚀 Next steps:")
        print("  1. Run: python scripts/prepare_data.py")
        print("  2. Configure ROIs in: data/rois/")
    else:
        print("❌ Dataset verification failed")

def create_sample_roi_config(data_dir):
    """Create a sample ROI configuration file."""
    roi_config = {
        "metadata": {
            "description": "Sample ROI configuration for PKLot dataset",
            "created": "2025-08-15",
            "format": "polygon coordinates (x,y)"
        },
        "scenes": {
            "PUCPR": {
                "description": "PUCPR parking lot",
                "image_size": [640, 480],
                "rois": [
                    {
                        "id": "slot_001",
                        "polygon": [[100, 150], [200, 150], [200, 250], [100, 250]],
                        "type": "parking_slot"
                    },
                    {
                        "id": "slot_002", 
                        "polygon": [[220, 150], [320, 150], [320, 250], [220, 250]],
                        "type": "parking_slot"
                    }
                ]
            }
        }
    }
    
    import json
    roi_file = data_dir / "rois" / "sample_rois.json"
    with open(roi_file, 'w') as f:
        json.dump(roi_config, f, indent=2)
    
    print(f"📝 Created sample ROI config: {roi_file}")

if __name__ == "__main__":
    main()
