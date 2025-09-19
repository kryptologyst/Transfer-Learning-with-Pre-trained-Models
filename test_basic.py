#!/usr/bin/env python3
"""
Basic Test Script - Verify Core Functionality
============================================
Tests the basic functionality without heavy dependencies
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test basic Python imports"""
    print("🧪 Testing basic imports...")
    
    try:
        import numpy as np
        print(f"✅ NumPy: {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print(f"✅ Pandas: {pd.__version__}")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✅ Matplotlib imported successfully")
    except ImportError as e:
        print(f"❌ Matplotlib import failed: {e}")
        return False
    
    try:
        import PIL
        print(f"✅ Pillow: {PIL.__version__}")
    except ImportError as e:
        print(f"❌ Pillow import failed: {e}")
        return False
    
    return True

def test_tensorflow():
    """Test TensorFlow import and basic functionality"""
    print("\n🧪 Testing TensorFlow...")
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow: {tf.__version__}")
        
        # Test basic tensor operations
        x = tf.constant([1, 2, 3, 4])
        y = tf.constant([2, 3, 4, 5])
        z = tf.add(x, y)
        print(f"✅ Basic tensor operations work: {z.numpy()}")
        
        # Check GPU availability
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU available: {len(gpus)} device(s)")
        else:
            print("ℹ️ No GPU detected, using CPU")
        
        return True
        
    except ImportError as e:
        print(f"❌ TensorFlow import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ TensorFlow test failed: {e}")
        return False

def test_streamlit():
    """Test Streamlit import"""
    print("\n🧪 Testing Streamlit...")
    
    try:
        import streamlit as st
        print(f"✅ Streamlit imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False

def test_project_files():
    """Test that all project files exist"""
    print("\n🧪 Testing project files...")
    
    required_files = [
        'transfer_learning_advanced.py',
        'data_generator.py',
        'streamlit_app.py',
        'requirements.txt',
        'README.md',
        '.gitignore',
        'LICENSE'
    ]
    
    missing_files = []
    for file in required_files:
        if Path(file).exists():
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - MISSING")
            missing_files.append(file)
    
    return len(missing_files) == 0

def test_data_generator():
    """Test the data generator module"""
    print("\n🧪 Testing data generator...")
    
    try:
        from data_generator import MockImageDatabase
        
        # Test database creation
        db = MockImageDatabase(":memory:")  # In-memory database for testing
        print("✅ MockImageDatabase created successfully")
        
        # Test image generation
        import numpy as np
        img = db.generate_synthetic_image('test_category', size=(64, 64))
        assert img.shape == (64, 64, 3), f"Expected (64, 64, 3), got {img.shape}"
        print("✅ Synthetic image generation works")
        
        db.close()
        return True
        
    except Exception as e:
        print(f"❌ Data generator test failed: {e}")
        return False

def test_transfer_learning_basic():
    """Test basic transfer learning module functionality"""
    print("\n🧪 Testing transfer learning module...")
    
    try:
        from transfer_learning_advanced import AdvancedTransferLearning
        
        # Test initialization
        tl = AdvancedTransferLearning(
            model_name='efficientnetv2-b0',
            input_shape=(224, 224, 3),
            num_classes=2,
            use_mixed_precision=False  # Disable for testing
        )
        print("✅ AdvancedTransferLearning initialized")
        
        # Test augmentation creation
        aug = tl.create_advanced_augmentation()
        print("✅ Advanced augmentation pipeline created")
        
        return True
        
    except Exception as e:
        print(f"❌ Transfer learning test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Running Basic Functionality Tests")
    print("=" * 50)
    
    tests = [
        ("Basic Imports", test_imports),
        ("TensorFlow", test_tensorflow),
        ("Streamlit", test_streamlit),
        ("Project Files", test_project_files),
        ("Data Generator", test_data_generator),
        ("Transfer Learning", test_transfer_learning_basic),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:20} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Project is ready to use.")
        print("\nNext steps:")
        print("1. Run: python3 run_demo.py")
        print("2. Or run: streamlit run streamlit_app.py")
    else:
        print("⚠️ Some tests failed. Check the output above for details.")
        print("Consider installing missing dependencies or fixing import issues.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
