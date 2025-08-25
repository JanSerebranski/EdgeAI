#!/usr/bin/env python3
"""
Real-time Parking Space Detection Demo

Demonstrates edge-optimized parking space detection using webcam or video input.
Displays ROI overlays with real-time occupancy status.
"""

import os
import cv2
import json
import yaml
import time
import argparse
import numpy as np
from pathlib import Path
import tensorflow as tf
from collections import deque

class ParkingDetector:
    """Real-time parking space detector using edge-optimized models."""
    
    def __init__(self, model_path, roi_config_path, config_path="configs/inference.yaml"):
        """Initialize the parking detector."""
        self.model_path = Path(model_path)
        self.roi_config_path = Path(roi_config_path)
        self.config_path = Path(config_path)
        
        # Load configuration
        self.load_config()
        
        # Load model
        self.load_model()
        
        # Load ROI definitions
        self.load_roi_definitions()
        
        # Initialize performance tracking
        self.fps_history = deque(maxlen=30)
        self.latency_history = deque(maxlen=100)
        
    def load_config(self):
        """Load inference configuration."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            # Default configuration
            self.config = {
                'inference': {
                    'confidence_threshold': 0.5,
                    'temporal_smoothing': True,
                    'smoothing_window': 5,
                    'input_size': [224, 224, 3]
                },
                'visualization': {
                    'show_roi': True,
                    'show_confidence': True,
                    'show_fps': True,
                    'roi_colors': {
                        'empty': [0, 255, 0],      # Green
                        'occupied': [0, 0, 255],   # Red
                        'unknown': [128, 128, 128] # Gray
                    }
                }
            }
    
    def load_model(self):
        """Load the trained model."""
        print(f"🔄 Loading model: {self.model_path}")
        
        if self.model_path.suffix == '.tflite':
            # Load TensorFlow Lite model
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            self.input_shape = self.input_details[0]['shape'][1:]  # Remove batch dimension
            self.model_type = 'tflite'
            
        elif self.model_path.suffix == '.h5':
            # Load Keras model
            self.model = tf.keras.models.load_model(str(self.model_path))
            self.input_shape = self.model.input_shape[1:]  # Remove batch dimension
            self.model_type = 'keras'
            
        else:
            raise ValueError(f"Unsupported model format: {self.model_path.suffix}")
        
        print(f"✅ Model loaded successfully")
        print(f"  📏 Input shape: {self.input_shape}")
        print(f"  🔧 Model type: {self.model_type}")
    
    def load_roi_definitions(self):
        """Load ROI definitions for parking spaces."""
        print(f"🔄 Loading ROI definitions: {self.roi_config_path}")
        
        if not self.roi_config_path.exists():
            print(f"❌ ROI config not found: {self.roi_config_path}")
            self.rois = []
            return
        
        with open(self.roi_config_path, 'r') as f:
            roi_data = json.load(f)
        
        self.rois = roi_data.get('rois', [])
        print(f"✅ Loaded {len(self.rois)} ROI definitions")
        
        # Initialize temporal smoothing
        if self.config['inference']['temporal_smoothing']:
            self.roi_history = {}
            for i, roi in enumerate(self.rois):
                self.roi_history[i] = deque(maxlen=self.config['inference']['smoothing_window'])
    
    def preprocess_roi(self, image, roi):
        """Extract and preprocess ROI from image."""
        # Extract polygon points
        points = np.array(roi['polygon'], dtype=np.int32)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(points)
        
        # Extract ROI
        roi_image = image[y:y+h, x:x+w]
        
        # Resize to model input size
        target_size = tuple(self.input_shape[:2])
        roi_resized = cv2.resize(roi_image, target_size)
        
        # Normalize
        roi_normalized = roi_resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        roi_batch = np.expand_dims(roi_normalized, axis=0)
        
        return roi_batch
    
    def predict_occupancy(self, roi_image):
        """Predict parking space occupancy."""
        start_time = time.perf_counter()
        
        if self.model_type == 'tflite':
            # TensorFlow Lite inference
            self.interpreter.set_tensor(self.input_details[0]['index'], roi_image)
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output_details[0]['index'])
            
        elif self.model_type == 'keras':
            # Keras inference
            output = self.model.predict(roi_image, verbose=0)
        
        end_time = time.perf_counter()
        latency = (end_time - start_time) * 1000  # Convert to ms
        
        # Get prediction
        if output.shape[-1] == 1:
            # Binary classification (sigmoid)
            confidence = float(output[0][0])
            is_occupied = confidence > self.config['inference']['confidence_threshold']
        else:
            # Multi-class classification (softmax)
            confidence = float(np.max(output[0]))
            is_occupied = np.argmax(output[0]) == 1  # Assuming class 1 is 'occupied'
        
        return is_occupied, confidence, latency
    
    def apply_temporal_smoothing(self, roi_idx, prediction):
        """Apply temporal smoothing to reduce flickering."""
        if not self.config['inference']['temporal_smoothing']:
            return prediction
        
        # Add prediction to history
        self.roi_history[roi_idx].append(prediction)
        
        # Calculate smoothed prediction
        if len(self.roi_history[roi_idx]) >= 3:
            # Use majority vote
            recent_predictions = list(self.roi_history[roi_idx])
            smoothed = sum(recent_predictions) > len(recent_predictions) / 2
            return smoothed
        
        return prediction
    
    def draw_roi_overlay(self, image, roi, roi_idx, is_occupied, confidence):
        """Draw ROI overlay with occupancy status."""
        # Get polygon points
        points = np.array(roi['polygon'], dtype=np.int32)
        
        # Choose color based on occupancy
        if is_occupied:
            color = tuple(self.config['visualization']['roi_colors']['occupied'])
        else:
            color = tuple(self.config['visualization']['roi_colors']['empty'])
        
        # Draw ROI polygon
        cv2.polylines(image, [points], True, color, 2)
        
        # Fill polygon with transparency
        overlay = image.copy()
        cv2.fillPoly(overlay, [points], color)
        cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
        
        # Add text label
        if self.config['visualization']['show_confidence']:
            label = f"ROI {roi_idx}: {'OCCUPIED' if is_occupied else 'EMPTY'}"
            if confidence is not None:
                label += f" ({confidence:.2f})"
        else:
            label = f"ROI {roi_idx}: {'OCCUPIED' if is_occupied else 'EMPTY'}"
        
        # Get text position (top-left of bounding box)
        x, y, w, h = cv2.boundingRect(points)
        text_pos = (x, y - 10 if y > 20 else y + 20)
        
        # Draw text background
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(image, 
                     (text_pos[0], text_pos[1] - text_size[1] - 5),
                     (text_pos[0] + text_size[0], text_pos[1] + 5),
                     (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(image, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def draw_performance_overlay(self, image):
        """Draw performance metrics overlay."""
        if not self.config['visualization']['show_fps']:
            return
        
        # Calculate current FPS
        if len(self.fps_history) > 1:
            current_fps = len(self.fps_history) / (self.fps_history[-1] - self.fps_history[0])
        else:
            current_fps = 0
        
        # Calculate average latency
        if self.latency_history:
            avg_latency = np.mean(list(self.latency_history))
            p95_latency = np.percentile(list(self.latency_history), 95)
        else:
            avg_latency = 0
            p95_latency = 0
        
        # Performance text
        perf_text = [
            f"FPS: {current_fps:.1f}",
            f"Latency: {avg_latency:.1f}ms (avg)",
            f"P95: {p95_latency:.1f}ms"
        ]
        
        # Draw performance overlay
        y_offset = 30
        for i, text in enumerate(perf_text):
            y_pos = y_offset + i * 25
            
            # Text background
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(image, (10, y_pos - text_size[1] - 5), 
                         (10 + text_size[0], y_pos + 5), (0, 0, 0), -1)
            
            # Text
            color = (0, 255, 0) if "P95" in text and p95_latency < 50 else (255, 255, 255)
            cv2.putText(image, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    def process_frame(self, frame):
        """Process a single frame for parking detection."""
        frame_start = time.perf_counter()
        
        # Process each ROI
        total_spaces = len(self.rois)
        occupied_spaces = 0
        
        for roi_idx, roi in enumerate(self.rois):
            try:
                # Extract and preprocess ROI
                roi_image = self.preprocess_roi(frame, roi)
                
                # Predict occupancy
                is_occupied, confidence, latency = self.predict_occupancy(roi_image)
                
                # Apply temporal smoothing
                is_occupied = self.apply_temporal_smoothing(roi_idx, is_occupied)
                
                # Update statistics
                if is_occupied:
                    occupied_spaces += 1
                
                self.latency_history.append(latency)
                
                # Draw ROI overlay
                self.draw_roi_overlay(frame, roi, roi_idx, is_occupied, confidence)
                
            except Exception as e:
                print(f"⚠️  Error processing ROI {roi_idx}: {e}")
                # Draw error ROI
                points = np.array(roi['polygon'], dtype=np.int32)
                cv2.polylines(frame, [points], True, (128, 128, 128), 2)
        
        # Draw occupancy summary
        occupancy_text = f"Occupancy: {occupied_spaces}/{total_spaces} ({occupied_spaces/total_spaces*100:.1f}%)"
        text_size = cv2.getTextSize(occupancy_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        
        # Position at bottom of frame
        text_pos = (10, frame.shape[0] - 20)
        cv2.rectangle(frame, 
                     (text_pos[0], text_pos[1] - text_size[1] - 5),
                     (text_pos[0] + text_size[0], text_pos[1] + 5),
                     (0, 0, 0), -1)
        cv2.putText(frame, occupancy_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw performance overlay
        self.draw_performance_overlay(frame)
        
        # Update FPS tracking
        frame_end = time.perf_counter()
        self.fps_history.append(frame_end)
        
        return frame
    
    def run_webcam_demo(self, camera_id=0):
        """Run real-time demo using webcam."""
        print(f"🎥 Starting webcam demo (Camera {camera_id})")
        print("Press 'q' to quit, 's' to save screenshot")
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"❌ Could not open camera {camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✅ Camera initialized successfully")
        print("🚀 Starting real-time detection...")
        
        frame_count = 0
        
        try:
            while True:
                # Capture frame
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to capture frame")
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Display frame
                cv2.imshow('Parking Space Detection - Press Q to quit', processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    screenshot_path = f"reports/demo_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, processed_frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\n⏹️  Demo stopped by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            
            # Print final statistics
            if self.latency_history:
                avg_latency = np.mean(list(self.latency_history))
                p95_latency = np.percentile(list(self.latency_history), 95)
                print(f"\n📊 Final Performance Statistics:")
                print(f"  Frames processed: {frame_count}")
                print(f"  Average latency: {avg_latency:.2f}ms")
                print(f"  P95 latency: {p95_latency:.2f}ms")
                print(f"  Target met: {'✅' if p95_latency < 50 else '❌'} (<50ms)")
    
    def run_video_demo(self, video_path):
        """Run demo using video file."""
        print(f"🎬 Starting video demo: {video_path}")
        
        # Open video file
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps
        
        print(f"✅ Video loaded successfully")
        print(f"  📊 {frame_count} frames, {fps:.1f} FPS, {duration:.1f}s duration")
        print("🚀 Starting video processing...")
        
        processed_frames = 0
        
        try:
            while True:
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Display frame
                cv2.imshow('Parking Detection - Video Demo (Press Q to quit)', processed_frame)
                
                # Control playback speed
                if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
                    break
                
                processed_frames += 1
                
                # Progress indicator
                if processed_frames % 30 == 0:
                    progress = (processed_frames / frame_count) * 100
                    print(f"  📈 Progress: {progress:.1f}% ({processed_frames}/{frame_count})")
        
        except KeyboardInterrupt:
            print("\n⏹️  Video demo stopped by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            
            print(f"\n✅ Video demo completed")
            print(f"  📊 Processed {processed_frames}/{frame_count} frames")

def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description='Real-time Parking Space Detection Demo')
    parser.add_argument('--model', required=True, help='Path to trained model (.h5 or .tflite)')
    parser.add_argument('--rois', required=True, help='Path to ROI configuration JSON')
    parser.add_argument('--source', default='0', help='Video source (camera ID or video file path)')
    parser.add_argument('--config', default='configs/inference.yaml', help='Inference configuration')
    
    args = parser.parse_args()
    
    print("🚀 Edge-AI Parking Detection Demo")
    print("=" * 60)
    
    # Validate inputs
    model_path = Path(args.model)
    roi_path = Path(args.rois)
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("   Please train the model first: python scripts/train_baseline.py")
        return
    
    if not roi_path.exists():
        print(f"❌ ROI config not found: {roi_path}")
        print("   Available ROI configs:")
        roi_dir = Path("data/processed")
        for roi_file in roi_dir.glob("roi_*.json"):
            print(f"     {roi_file}")
        return
    
    # Initialize detector
    try:
        detector = ParkingDetector(model_path, roi_path, args.config)
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        return
    
    # Run demo
    try:
        if args.source.isdigit():
            # Webcam demo
            camera_id = int(args.source)
            detector.run_webcam_demo(camera_id)
        else:
            # Video file demo
            video_path = Path(args.source)
            if not video_path.exists():
                print(f"❌ Video file not found: {video_path}")
                return
            detector.run_video_demo(video_path)
            
    except Exception as e:
        print(f"❌ Demo failed: {e}")

if __name__ == "__main__":
    main()
