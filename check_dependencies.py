#!/usr/bin/env python3
"""
Dependency Checker and Installer for Edge-AI Parking Detection
Checks and installs all required packages for the project
"""

import sys
import subprocess
import importlib
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required!")
        return False
    
    print("✅ Python version is compatible")
    return True

def install_package(package_name, pip_name=None):
    """Install a package using pip."""
    if pip_name is None:
        pip_name = package_name
    
    try:
        print(f"📦 Installing {package_name}...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", pip_name, "--quiet"
        ])
        print(f"✅ {package_name} installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package_name}: {e}")
        return False

def check_package(package_name, import_name=None):
    """Check if a package is installed and importable."""
    if import_name is None:
        import_name = package_name
    
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✅ {package_name} {version}")
        return True
    except ImportError:
        print(f"❌ {package_name} not found")
        return False

def check_tensorflow():
    """Check TensorFlow installation and GPU support."""
    print("\n🤖 Checking TensorFlow...")
    
    if not check_package("tensorflow", "tensorflow"):
        print("📦 Installing TensorFlow...")
        if install_package("tensorflow"):
            check_package("tensorflow", "tensorflow")
        else:
            return False
    
    # Check TensorFlow version and GPU
    try:
        import tensorflow as tf
        print(f"   TensorFlow version: {tf.__version__}")
        
        # Check GPU availability
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"   GPU devices found: {len(gpus)}")
            for gpu in gpus:
                print(f"     - {gpu.name}")
        else:
            print("   ⚠️  No GPU devices found (CPU only)")
        
        # Test basic functionality
        print("   Testing TensorFlow...")
        x = tf.constant([[1, 2], [3, 4]])
        y = tf.constant([[5, 6], [7, 8]])
        z = tf.matmul(x, y)
        print(f"   ✅ TensorFlow test successful: {z.numpy()}")
        
        return True
    except Exception as e:
        print(f"❌ TensorFlow test failed: {e}")
        return False

def check_opencv():
    """Check OpenCV installation."""
    print("\n📷 Checking OpenCV...")
    
    if not check_package("opencv-python", "cv2"):
        print("📦 Installing OpenCV...")
        if install_package("opencv-python"):
            check_package("opencv-python", "cv2")
        else:
            return False
    
    # Test OpenCV
    try:
        import cv2
        import numpy as np
        print(f"   OpenCV version: {cv2.__version__}")
        
        # Test basic functionality
        print("   Testing OpenCV...")
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print("   ✅ OpenCV test successful")
        
        return True
    except Exception as e:
        print(f"❌ OpenCV test failed: {e}")
        return False

def check_pyyaml():
    """Check PyYAML installation."""
    print("\n📄 Checking PyYAML...")
    
    if not check_package("PyYAML", "yaml"):
        print("📦 Installing PyYAML...")
        if install_package("PyYAML"):
            check_package("PyYAML", "yaml")
        else:
            return False
    
    # Test YAML
    try:
        import yaml
        test_data = {"test": "value", "number": 42}
        yaml_str = yaml.dump(test_data)
        loaded_data = yaml.safe_load(yaml_str)
        print("   ✅ PyYAML test successful")
        return True
    except Exception as e:
        print(f"❌ PyYAML test failed: {e}")
        return False

def check_other_dependencies():
    """Check other required packages."""
    print("\n📚 Checking other dependencies...")
    
    dependencies = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "sklearn"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("tqdm", "tqdm"),
    ]
    
    missing = []
    for package_name, import_name in dependencies:
        if not check_package(package_name, import_name):
            missing.append(package_name)
    
    if missing:
        print(f"\n📦 Installing missing packages: {', '.join(missing)}")
        for package in missing:
            install_package(package)
    
    return len(missing) == 0

def check_optional_dependencies():
    """Check optional dependencies."""
    print("\n🔧 Checking optional dependencies...")
    
    optional_deps = [
        ("tf2onnx", "tf2onnx"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ]
    
    for package_name, import_name in optional_deps:
        if check_package(package_name, import_name):
            print(f"   ✅ {package_name} available")
        else:
            print(f"   ⚠️  {package_name} not installed (optional)")

def check_project_structure():
    """Check if project structure is correct."""
    print("\n📁 Checking project structure...")
    
    required_dirs = [
        "data/processed/roi_splits",
        "models",
        "configs",
        "scripts",
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"   ✅ {dir_path}")
        else:
            print(f"   ❌ {dir_path} (missing)")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\n⚠️  Missing directories: {', '.join(missing_dirs)}")
        print("   Please ensure the project structure is correct")
    
    return len(missing_dirs) == 0

def main():
    """Main dependency checker."""
    print("🔍 Edge-AI Parking Detection - Dependency Checker")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Import numpy for testing
    try:
        import numpy as np
    except ImportError:
        print("📦 Installing numpy...")
        install_package("numpy")
        import numpy as np
    
    # Check core dependencies
    success = True
    
    if not check_tensorflow():
        success = False
    
    if not check_opencv():
        success = False
    
    if not check_pyyaml():
        success = False
    
    if not check_other_dependencies():
        success = False
    
    # Check optional dependencies
    check_optional_dependencies()
    
    # Check project structure
    check_project_structure()
    
    # Summary
    print("\n" + "=" * 60)
    if success:
        print("✅ All core dependencies are installed and working!")
        print("🚀 You can now run the training scripts")
    else:
        print("❌ Some dependencies failed to install")
        print("   Please check the error messages above")
    
    return success

if __name__ == "__main__":
    main()
