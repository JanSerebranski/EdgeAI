#!/usr/bin/env python3
"""
ROI Definition Script for PKLot Dataset

Creates Region of Interest (ROI) definitions for parking spaces
based on the PKLot dataset structure and annotations.
"""

import json
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict

def analyze_coco_annotations():
    """Analyze COCO annotations to understand the parking space structure."""
    print("🔍 Analyzing COCO Annotations for ROI Extraction")
    print("=" * 50)
    
    # Look for COCO annotation files
    data_dir = Path("../data/raw")
    annotation_files = list(data_dir.rglob("*.json"))
    
    if not annotation_files:
        print("❌ No COCO annotation files found")
        return None
    
    print(f"Found {len(annotation_files)} JSON files:")
    for f in annotation_files:
        print(f"  - {f.relative_to(data_dir)}")
    
    # Try to load the first annotation file
    for ann_file in annotation_files:
        try:
            with open(ann_file, 'r') as f:
                annotations = json.load(f)
            
            print(f"\n📋 Analyzing {ann_file.name}:")
            
            # Check COCO format structure
            if 'images' in annotations and 'annotations' in annotations:
                print(f"  Images: {len(annotations['images'])}")
                print(f"  Annotations: {len(annotations['annotations'])}")
                
                if 'categories' in annotations:
                    print(f"  Categories: {len(annotations['categories'])}")
                    for cat in annotations['categories']:
                        print(f"    - {cat['id']}: {cat['name']}")
                
                return annotations
            else:
                print(f"  Not a standard COCO format file")
                
        except Exception as e:
            print(f"  Error reading {ann_file.name}: {e}")
    
    return None

def extract_rois_from_annotations(annotations, max_images=5):
    """Extract ROI definitions from COCO annotations."""
    print(f"\n🎯 Extracting ROIs from Annotations")
    print("=" * 50)
    
    if not annotations:
        print("❌ No annotations provided")
        return {}
    
    # Group annotations by image
    image_annotations = defaultdict(list)
    image_info = {img['id']: img for img in annotations['images']}
    
    for ann in annotations['annotations']:
        image_annotations[ann['image_id']].append(ann)
    
    roi_definitions = {}
    
    # Process first few images to create ROI templates
    processed_count = 0
    for image_id, anns in image_annotations.items():
        if processed_count >= max_images:
            break
            
        if image_id not in image_info:
            continue
            
        img_info = image_info[image_id]
        img_filename = img_info['file_name']
        
        print(f"\nProcessing {img_filename}:")
        print(f"  Found {len(anns)} parking spaces")
        
        # Create ROI definition for this image
        rois = []
        for i, ann in enumerate(anns):
            bbox = ann['bbox']  # [x, y, width, height]
            
            # Convert to polygon format (rectangle)
            x, y, w, h = bbox
            polygon = [
                [x, y],
                [x + w, y],
                [x + w, y + h],
                [x, y + h]
            ]
            
            roi = {
                'id': f"parking_slot_{i+1:03d}",
                'polygon': polygon,
                'bbox': bbox,
                'category_id': ann['category_id'],
                'type': 'parking_slot'
            }
            rois.append(roi)
        
        # Create scene definition
        scene_name = Path(img_filename).stem
        roi_definitions[scene_name] = {
            'description': f'Parking lot scene from {img_filename}',
            'image_size': [img_info['width'], img_info['height']],
            'image_file': img_filename,
            'total_slots': len(rois),
            'rois': rois
        }
        
        processed_count += 1
    
    return roi_definitions

def create_generic_roi_templates():
    """Create generic ROI templates for different parking lot layouts."""
    print(f"\n🏗️  Creating Generic ROI Templates")
    print("=" * 50)
    
    templates = {
        'grid_layout_6x4': {
            'description': 'Standard 6x4 parking grid layout',
            'image_size': [640, 640],
            'total_slots': 24,
            'layout_type': 'grid',
            'rois': []
        },
        'angled_parking': {
            'description': 'Angled parking spaces (45 degrees)',
            'image_size': [640, 640],
            'total_slots': 12,
            'layout_type': 'angled',
            'rois': []
        },
        'parallel_parking': {
            'description': 'Parallel parking along street',
            'image_size': [640, 640],
            'total_slots': 8,
            'layout_type': 'parallel',
            'rois': []
        }
    }
    
    # Generate grid layout ROIs
    grid_template = templates['grid_layout_6x4']
    slot_width = 80
    slot_height = 120
    start_x = 80
    start_y = 50
    spacing_x = 90
    spacing_y = 130
    
    slot_id = 1
    for row in range(4):
        for col in range(6):
            x = start_x + col * spacing_x
            y = start_y + row * spacing_y
            
            polygon = [
                [x, y],
                [x + slot_width, y],
                [x + slot_width, y + slot_height],
                [x, y + slot_height]
            ]
            
            roi = {
                'id': f"slot_{slot_id:03d}",
                'polygon': polygon,
                'bbox': [x, y, slot_width, slot_height],
                'row': row + 1,
                'col': col + 1,
                'type': 'parking_slot'
            }
            
            grid_template['rois'].append(roi)
            slot_id += 1
    
    # Generate angled parking ROIs
    angled_template = templates['angled_parking']
    angle_deg = 45
    angle_rad = np.radians(angle_deg)
    
    for i in range(12):
        # Calculate angled rectangle
        center_x = 100 + i * 45
        center_y = 320
        width = 70
        height = 140
        
        # Create angled rectangle
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Rectangle corners before rotation
        corners = np.array([
            [-width/2, -height/2],
            [width/2, -height/2],
            [width/2, height/2],
            [-width/2, height/2]
        ])
        
        # Rotate and translate
        rotated_corners = []
        for corner in corners:
            x_rot = corner[0] * cos_a - corner[1] * sin_a + center_x
            y_rot = corner[0] * sin_a + corner[1] * cos_a + center_y
            rotated_corners.append([int(x_rot), int(y_rot)])
        
        roi = {
            'id': f"angled_slot_{i+1:03d}",
            'polygon': rotated_corners,
            'center': [center_x, center_y],
            'angle': angle_deg,
            'type': 'parking_slot'
        }
        
        angled_template['rois'].append(roi)
    
    print(f"✅ Created {len(templates)} ROI templates")
    for name, template in templates.items():
        print(f"  - {name}: {template['total_slots']} slots")
    
    return templates

def visualize_rois(roi_definition, output_path=None):
    """Visualize ROI definitions on a sample image."""
    print(f"\n🎨 Visualizing ROIs")
    print("=" * 50)
    
    # Create a blank image or load sample image
    img_size = roi_definition.get('image_size', [640, 640])
    img = np.ones((img_size[1], img_size[0], 3), dtype=np.uint8) * 240  # Light gray background
    
    # Draw ROIs
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for i, roi in enumerate(roi_definition['rois']):
        color = colors[i % len(colors)]
        polygon = np.array(roi['polygon'], dtype=np.int32)
        
        # Draw filled polygon with transparency
        overlay = img.copy()
        cv2.fillPoly(overlay, [polygon], color)
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
        
        # Draw polygon outline
        cv2.polylines(img, [polygon], True, color, 2)
        
        # Add slot ID text
        center = np.mean(polygon, axis=0).astype(int)
        cv2.putText(img, roi['id'], tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Add title
    title = roi_definition.get('description', 'ROI Visualization')
    cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    if output_path:
        cv2.imwrite(str(output_path), img)
        print(f"✅ Visualization saved to: {output_path}")
    
    return img

def save_roi_definitions(roi_definitions, output_dir="../data/processed"):
    """Save ROI definitions to JSON files."""
    print(f"\n💾 Saving ROI Definitions")
    print("=" * 50)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save individual scene ROIs
    for scene_name, roi_def in roi_definitions.items():
        filename = f"roi_{scene_name}.json"
        filepath = output_path / filename
        
        with open(filepath, 'w') as f:
            json.dump(roi_def, f, indent=2)
        
        print(f"✅ Saved {scene_name}: {filepath}")
    
    # Save combined ROI configuration
    combined_config = {
        'metadata': {
            'description': 'ROI definitions for PKLot parking dataset',
            'created': '2025-08-15',
            'format': 'polygon coordinates (x,y)',
            'coordinate_system': 'image_pixels'
        },
        'scenes': roi_definitions
    }
    
    combined_path = output_path / "parking_rois.json"
    with open(combined_path, 'w') as f:
        json.dump(combined_config, f, indent=2)
    
    print(f"✅ Combined config saved: {combined_path}")
    
    return combined_path

def create_roi_visualization_report(roi_definitions, output_dir="reports"):
    """Create a visualization report for all ROI definitions."""
    print(f"\n📊 Creating ROI Visualization Report")
    print("=" * 50)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create visualizations for each ROI definition
    for scene_name, roi_def in roi_definitions.items():
        viz_path = output_path / f"roi_viz_{scene_name}.png"
        visualize_rois(roi_def, viz_path)
    
    # Create summary report
    report = f"""# ROI Definition Report

Generated: 2025-08-15

## Summary
- Total scenes: {len(roi_definitions)}
- Total parking slots: {sum(len(roi_def['rois']) for roi_def in roi_definitions.values())}

## Scene Details
"""
    
    for scene_name, roi_def in roi_definitions.items():
        report += f"""
### {scene_name}
- Description: {roi_def.get('description', 'N/A')}
- Image size: {roi_def.get('image_size', 'N/A')}
- Parking slots: {len(roi_def['rois'])}
- Layout type: {roi_def.get('layout_type', 'detected')}
"""
    
    report_path = output_path / "roi_definitions_report.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"✅ Report saved: {report_path}")

def main():
    """Main ROI definition function."""
    print("🚀 Creating ROI Definitions for PKLot Dataset")
    print("=" * 60)
    
    # Try to extract ROIs from COCO annotations
    annotations = analyze_coco_annotations()
    
    if annotations:
        print("\n✅ Using COCO annotations for ROI extraction")
        roi_definitions = extract_rois_from_annotations(annotations)
    else:
        print("\n⚠️  No COCO annotations found, creating generic templates")
        roi_definitions = {}
    
    # Add generic templates
    templates = create_generic_roi_templates()
    roi_definitions.update(templates)
    
    if roi_definitions:
        # Save ROI definitions
        config_path = save_roi_definitions(roi_definitions)
        
        # Create visualization report
        create_roi_visualization_report(roi_definitions)
        
        print(f"\n✅ ROI Definition Complete!")
        print("=" * 60)
        print(f"📁 ROI configs saved to: data/processed/")
        print(f"📊 Visualizations saved to: reports/")
        print(f"🎯 Total scenes: {len(roi_definitions)}")
        print(f"🅿️  Total parking slots: {sum(len(roi_def['rois']) for roi_def in roi_definitions.values())}")
        
        print(f"\n🚀 Next steps:")
        print("1. Review ROI visualizations in reports/")
        print("2. Adjust ROI definitions if needed")
        print("3. Proceed with baseline model training")
        
    else:
        print("❌ No ROI definitions created")

if __name__ == "__main__":
    main()
