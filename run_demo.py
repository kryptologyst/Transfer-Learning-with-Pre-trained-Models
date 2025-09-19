#!/usr/bin/env python3
"""
Demo Script for Advanced Transfer Learning
=========================================
Quick demonstration of the transfer learning pipeline
"""

import sys
import logging
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from transfer_learning_advanced import AdvancedTransferLearning, create_sample_dataset
from data_generator import create_balanced_dataset
import tensorflow as tf

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_quick_demo():
    """Run a quick demonstration of the transfer learning pipeline"""
    
    print("🚀 Starting Advanced Transfer Learning Demo")
    print("=" * 50)
    
    # Step 1: Generate sample dataset
    print("\n📊 Step 1: Generating sample dataset...")
    try:
        dataset_info = create_balanced_dataset(
            output_dir="demo_dataset",
            samples_per_class=100  # Small dataset for quick demo
        )
        print(f"✅ Generated {dataset_info['total_samples']} images")
        print(f"   Categories: {dataset_info['categories']}")
        print(f"   Splits: {dataset_info['splits']}")
    except Exception as e:
        print(f"❌ Error generating dataset: {e}")
        return False
    
    # Step 2: Initialize transfer learning pipeline
    print("\n🤖 Step 2: Initializing transfer learning pipeline...")
    try:
        tl = AdvancedTransferLearning(
            model_name='efficientnetv2-b0',
            input_shape=(224, 224, 3),
            num_classes=2,
            use_mixed_precision=True
        )
        print("✅ Pipeline initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing pipeline: {e}")
        return False
    
    # Step 3: Build model
    print("\n🏗️ Step 3: Building model...")
    try:
        model = tl.build_model(dropout_rate=0.3)
        print(f"✅ Model built with {model.count_params():,} parameters")
    except Exception as e:
        print(f"❌ Error building model: {e}")
        return False
    
    # Step 4: Create sample data for training
    print("\n📈 Step 4: Creating training data...")
    try:
        X, y = create_sample_dataset(num_samples=200, num_classes=2)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        
        # Create datasets
        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(16).prefetch(tf.data.AUTOTUNE)
        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(16).prefetch(tf.data.AUTOTUNE)
        test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(16).prefetch(tf.data.AUTOTUNE)
        
        print(f"✅ Training data prepared:")
        print(f"   Train samples: {len(X_train)}")
        print(f"   Validation samples: {len(X_val)}")
        print(f"   Test samples: {len(X_test)}")
    except Exception as e:
        print(f"❌ Error preparing data: {e}")
        return False
    
    # Step 5: Quick training
    print("\n🎯 Step 5: Training model (quick demo - 3 epochs)...")
    try:
        callbacks = tl.create_callbacks(model_name='demo_model')
        
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=3,  # Quick demo
            callbacks=callbacks[:2],  # Only use EarlyStopping and ReduceLROnPlateau
            verbose=1
        )
        
        tl.history = history
        print("✅ Training completed successfully")
        
        # Show final metrics
        final_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        print(f"   Final Training Accuracy: {final_acc:.4f}")
        print(f"   Final Validation Accuracy: {final_val_acc:.4f}")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False
    
    # Step 6: Evaluation
    print("\n📊 Step 6: Evaluating model...")
    try:
        # Simple evaluation
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        print(f"✅ Test Accuracy: {test_acc:.4f}")
        print(f"   Test Loss: {test_loss:.4f}")
        
        # Generate predictions for a few samples
        sample_predictions = model.predict(test_ds.take(1), verbose=0)
        print(f"   Sample prediction shape: {sample_predictions.shape}")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        return False
    
    # Step 7: Save model info
    print("\n💾 Step 7: Saving model information...")
    try:
        tl.save_model_info('demo_model_info.json')
        print("✅ Model information saved")
    except Exception as e:
        print(f"❌ Error saving model info: {e}")
        return False
    
    print("\n🎉 Demo completed successfully!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Run 'streamlit run streamlit_app.py' for interactive interface")
    print("2. Check 'demo_model_info.json' for model details")
    print("3. Explore 'demo_dataset/' for generated images")
    print("4. Modify parameters in the scripts for your use case")
    
    return True

def run_streamlit_demo():
    """Instructions for running the Streamlit demo"""
    print("\n🌐 Streamlit Web Interface Demo")
    print("=" * 40)
    print("To run the interactive web interface:")
    print("1. Open terminal in this directory")
    print("2. Run: streamlit run streamlit_app.py")
    print("3. Open browser to: http://localhost:8501")
    print("\nFeatures available in web interface:")
    print("• Interactive dataset generation")
    print("• Model configuration and training")
    print("• Real-time training visualization")
    print("• Model evaluation and metrics")
    print("• Image upload and inference")
    print("• Batch prediction capabilities")

if __name__ == "__main__":
    print("🧠 Advanced Transfer Learning Project")
    print("Choose demo option:")
    print("1. Quick CLI Demo (recommended)")
    print("2. Streamlit Web Interface Info")
    
    try:
        choice = input("\nEnter choice (1 or 2): ").strip()
        
        if choice == "1":
            success = run_quick_demo()
            if success:
                run_streamlit_demo()
        elif choice == "2":
            run_streamlit_demo()
        else:
            print("Invalid choice. Running quick demo...")
            run_quick_demo()
            
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("Please check your Python environment and dependencies")
