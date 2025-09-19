"""
Streamlit Web UI for Advanced Transfer Learning
==============================================
Interactive web interface for training and testing transfer learning models
"""

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

# Import our custom modules
from transfer_learning_advanced import AdvancedTransferLearning, create_sample_dataset
from data_generator import MockImageDatabase, create_balanced_dataset

# Configure Streamlit page
st.set_page_config(
    page_title="Advanced Transfer Learning Hub",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .info-box {
        background-color: #e7f3ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196F3;
    }
</style>
""", unsafe_allow_html=True)

class TransferLearningUI:
    """Streamlit UI for Transfer Learning Pipeline"""
    
    def __init__(self):
        self.initialize_session_state()
    
    def initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        if 'model' not in st.session_state:
            st.session_state.model = None
        if 'training_history' not in st.session_state:
            st.session_state.training_history = None
        if 'dataset_generated' not in st.session_state:
            st.session_state.dataset_generated = False
        if 'model_trained' not in st.session_state:
            st.session_state.model_trained = False
    
    def render_header(self):
        """Render the main header"""
        st.markdown('<h1 class="main-header">🧠 Advanced Transfer Learning Hub</h1>', 
                   unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <h3>🚀 Features</h3>
        <ul>
            <li>Multiple pre-trained model architectures (EfficientNet, ResNet, MobileNet, ViT)</li>
            <li>Advanced data augmentation with Albumentations</li>
            <li>Gradual unfreezing and fine-tuning strategies</li>
            <li>Mixed precision training for faster performance</li>
            <li>Interactive model evaluation and visualization</li>
            <li>Mock dataset generation for testing</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render the sidebar with configuration options"""
        st.sidebar.header("🔧 Configuration")
        
        # Model selection
        model_options = [
            'efficientnetv2-b0', 'efficientnetv2-b1', 
            'resnet50v2', 'mobilenetv3', 'vit-b16'
        ]
        selected_model = st.sidebar.selectbox(
            "Select Pre-trained Model",
            model_options,
            help="Choose the base model architecture for transfer learning"
        )
        
        # Training parameters
        st.sidebar.subheader("Training Parameters")
        
        num_classes = st.sidebar.number_input(
            "Number of Classes", 
            min_value=2, 
            max_value=100, 
            value=2,
            help="Number of output classes for classification"
        )
        
        batch_size = st.sidebar.selectbox(
            "Batch Size", 
            [16, 32, 64, 128], 
            index=1,
            help="Training batch size"
        )
        
        epochs = st.sidebar.slider(
            "Training Epochs", 
            min_value=1, 
            max_value=50, 
            value=10,
            help="Number of training epochs"
        )
        
        dropout_rate = st.sidebar.slider(
            "Dropout Rate", 
            min_value=0.0, 
            max_value=0.8, 
            value=0.3, 
            step=0.1,
            help="Dropout rate for regularization"
        )
        
        use_mixed_precision = st.sidebar.checkbox(
            "Use Mixed Precision", 
            value=True,
            help="Enable mixed precision training for faster performance"
        )
        
        return {
            'model_name': selected_model,
            'num_classes': num_classes,
            'batch_size': batch_size,
            'epochs': epochs,
            'dropout_rate': dropout_rate,
            'use_mixed_precision': use_mixed_precision
        }
    
    def render_dataset_section(self):
        """Render dataset generation and management section"""
        st.header("📊 Dataset Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Generate Mock Dataset")
            
            samples_per_class = st.number_input(
                "Samples per Class", 
                min_value=10, 
                max_value=1000, 
                value=200,
                help="Number of synthetic images to generate per class"
            )
            
            if st.button("🎲 Generate Dataset", type="primary"):
                with st.spinner("Generating synthetic dataset..."):
                    try:
                        dataset_info = create_balanced_dataset(
                            output_dir="mock_dataset",
                            samples_per_class=samples_per_class
                        )
                        
                        st.session_state.dataset_generated = True
                        
                        st.markdown('<div class="success-message">✅ Dataset generated successfully!</div>', 
                                   unsafe_allow_html=True)
                        
                        # Display dataset info
                        st.json(dataset_info)
                        
                    except Exception as e:
                        st.error(f"Error generating dataset: {str(e)}")
        
        with col2:
            st.subheader("Upload Custom Dataset")
            
            uploaded_files = st.file_uploader(
                "Upload Images",
                type=['png', 'jpg', 'jpeg'],
                accept_multiple_files=True,
                help="Upload your own images for training"
            )
            
            if uploaded_files:
                st.success(f"Uploaded {len(uploaded_files)} images")
                
                # Display sample images
                if len(uploaded_files) > 0:
                    st.subheader("Sample Images")
                    cols = st.columns(min(4, len(uploaded_files)))
                    
                    for i, uploaded_file in enumerate(uploaded_files[:4]):
                        with cols[i]:
                            image = Image.open(uploaded_file)
                            st.image(image, caption=uploaded_file.name, use_column_width=True)
    
    def render_model_section(self, config: Dict):
        """Render model building and training section"""
        st.header("🤖 Model Training")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Configuration")
            
            # Display current configuration
            config_df = pd.DataFrame([
                {"Parameter": "Model Architecture", "Value": config['model_name']},
                {"Parameter": "Number of Classes", "Value": config['num_classes']},
                {"Parameter": "Batch Size", "Value": config['batch_size']},
                {"Parameter": "Training Epochs", "Value": config['epochs']},
                {"Parameter": "Dropout Rate", "Value": config['dropout_rate']},
                {"Parameter": "Mixed Precision", "Value": config['use_mixed_precision']}
            ])
            
            st.dataframe(config_df, use_container_width=True)
            
            if st.button("🏗️ Build Model", type="primary"):
                with st.spinner("Building model..."):
                    try:
                        tl = AdvancedTransferLearning(
                            model_name=config['model_name'],
                            input_shape=(224, 224, 3),
                            num_classes=config['num_classes'],
                            use_mixed_precision=config['use_mixed_precision']
                        )
                        
                        model = tl.build_model(dropout_rate=config['dropout_rate'])
                        st.session_state.model = tl
                        
                        st.success(f"✅ Model built successfully! Total parameters: {model.count_params():,}")
                        
                        # Display model summary
                        buffer = io.StringIO()
                        model.summary(print_fn=lambda x: buffer.write(x + '\n'))
                        model_summary = buffer.getvalue()
                        
                        with st.expander("View Model Architecture"):
                            st.text(model_summary)
                            
                    except Exception as e:
                        st.error(f"Error building model: {str(e)}")
        
        with col2:
            st.subheader("Training Progress")
            
            if st.session_state.model is not None:
                if st.button("🚀 Start Training", type="primary"):
                    self.train_model(config)
            else:
                st.info("Please build a model first")
    
    def train_model(self, config: Dict):
        """Train the model with progress tracking"""
        if not st.session_state.dataset_generated:
            st.warning("Please generate a dataset first")
            return
        
        with st.spinner("Training model..."):
            try:
                # Create sample dataset for demonstration
                X, y = create_sample_dataset(num_samples=1000, num_classes=config['num_classes'])
                
                # Split data
                from sklearn.model_selection import train_test_split
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
                
                # Create datasets
                train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(config['batch_size']).prefetch(tf.data.AUTOTUNE)
                val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(config['batch_size']).prefetch(tf.data.AUTOTUNE)
                
                # Create progress bars
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Custom callback for Streamlit progress
                class StreamlitCallback(tf.keras.callbacks.Callback):
                    def __init__(self, total_epochs):
                        self.total_epochs = total_epochs
                    
                    def on_epoch_end(self, epoch, logs=None):
                        progress = (epoch + 1) / self.total_epochs
                        progress_bar.progress(progress)
                        
                        status_text.text(f"Epoch {epoch + 1}/{self.total_epochs} - "
                                       f"Loss: {logs.get('loss', 0):.4f} - "
                                       f"Accuracy: {logs.get('accuracy', 0):.4f} - "
                                       f"Val Loss: {logs.get('val_loss', 0):.4f} - "
                                       f"Val Accuracy: {logs.get('val_accuracy', 0):.4f}")
                
                # Train model
                callbacks = st.session_state.model.create_callbacks()
                callbacks.append(StreamlitCallback(config['epochs']))
                
                history = st.session_state.model.model.fit(
                    train_ds,
                    validation_data=val_ds,
                    epochs=config['epochs'],
                    callbacks=callbacks,
                    verbose=0
                )
                
                st.session_state.training_history = history
                st.session_state.model_trained = True
                
                progress_bar.progress(1.0)
                status_text.text("Training completed!")
                
                st.success("🎉 Model training completed successfully!")
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")
    
    def render_evaluation_section(self):
        """Render model evaluation and visualization section"""
        st.header("📈 Model Evaluation")
        
        if not st.session_state.model_trained:
            st.info("Please train a model first to see evaluation results")
            return
        
        if st.session_state.training_history is None:
            st.warning("No training history available")
            return
        
        # Training history visualization
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Training History")
            
            # Create interactive plots with Plotly
            history = st.session_state.training_history.history
            epochs = range(1, len(history['accuracy']) + 1)
            
            # Accuracy plot
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(x=list(epochs), y=history['accuracy'], 
                                       mode='lines+markers', name='Training Accuracy',
                                       line=dict(color='blue')))
            fig_acc.add_trace(go.Scatter(x=list(epochs), y=history['val_accuracy'], 
                                       mode='lines+markers', name='Validation Accuracy',
                                       line=dict(color='red')))
            fig_acc.update_layout(title='Model Accuracy', xaxis_title='Epoch', 
                                yaxis_title='Accuracy', hovermode='x unified')
            st.plotly_chart(fig_acc, use_container_width=True)
            
            # Loss plot
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(x=list(epochs), y=history['loss'], 
                                        mode='lines+markers', name='Training Loss',
                                        line=dict(color='blue')))
            fig_loss.add_trace(go.Scatter(x=list(epochs), y=history['val_loss'], 
                                        mode='lines+markers', name='Validation Loss',
                                        line=dict(color='red')))
            fig_loss.update_layout(title='Model Loss', xaxis_title='Epoch', 
                                 yaxis_title='Loss', hovermode='x unified')
            st.plotly_chart(fig_loss, use_container_width=True)
        
        with col2:
            st.subheader("Performance Metrics")
            
            # Display final metrics
            final_metrics = {
                'Final Training Accuracy': f"{history['accuracy'][-1]:.4f}",
                'Final Validation Accuracy': f"{history['val_accuracy'][-1]:.4f}",
                'Final Training Loss': f"{history['loss'][-1]:.4f}",
                'Final Validation Loss': f"{history['val_loss'][-1]:.4f}",
                'Best Validation Accuracy': f"{max(history['val_accuracy']):.4f}",
                'Lowest Validation Loss': f"{min(history['val_loss']):.4f}"
            }
            
            for metric, value in final_metrics.items():
                st.metric(metric, value)
            
            # Additional metrics if available
            if 'precision' in history:
                st.subheader("Additional Metrics")
                
                # Precision and Recall
                fig_metrics = make_subplots(rows=2, cols=1, 
                                          subplot_titles=['Precision', 'Recall'])
                
                fig_metrics.add_trace(go.Scatter(x=list(epochs), y=history['precision'], 
                                               name='Training Precision'), row=1, col=1)
                fig_metrics.add_trace(go.Scatter(x=list(epochs), y=history['val_precision'], 
                                               name='Validation Precision'), row=1, col=1)
                
                fig_metrics.add_trace(go.Scatter(x=list(epochs), y=history['recall'], 
                                               name='Training Recall'), row=2, col=1)
                fig_metrics.add_trace(go.Scatter(x=list(epochs), y=history['val_recall'], 
                                               name='Validation Recall'), row=2, col=1)
                
                fig_metrics.update_layout(height=600, showlegend=True)
                st.plotly_chart(fig_metrics, use_container_width=True)
    
    def render_inference_section(self):
        """Render model inference section"""
        st.header("🔮 Model Inference")
        
        if not st.session_state.model_trained:
            st.info("Please train a model first to perform inference")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Upload Image for Prediction")
            
            uploaded_image = st.file_uploader(
                "Choose an image...",
                type=['png', 'jpg', 'jpeg'],
                help="Upload an image to get model predictions"
            )
            
            if uploaded_image is not None:
                # Display uploaded image
                image = Image.open(uploaded_image)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                if st.button("🎯 Predict", type="primary"):
                    with st.spinner("Making prediction..."):
                        try:
                            # Preprocess image
                            img_array = np.array(image.resize((224, 224)))
                            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                                img_array = img_array / 255.0
                                img_array = np.expand_dims(img_array, axis=0)
                                
                                # Make prediction
                                predictions = st.session_state.model.model.predict(img_array)
                                predicted_class = np.argmax(predictions[0])
                                confidence = predictions[0][predicted_class]
                                
                                st.success(f"Predicted Class: {predicted_class}")
                                st.success(f"Confidence: {confidence:.4f}")
                                
                                # Show all class probabilities
                                prob_df = pd.DataFrame({
                                    'Class': [f'Class {i}' for i in range(len(predictions[0]))],
                                    'Probability': predictions[0]
                                })
                                
                                fig_prob = px.bar(prob_df, x='Class', y='Probability',
                                                title='Class Probabilities')
                                st.plotly_chart(fig_prob, use_container_width=True)
                                
                            else:
                                st.error("Please upload a valid RGB image")
                                
                        except Exception as e:
                            st.error(f"Error during prediction: {str(e)}")
        
        with col2:
            st.subheader("Batch Prediction")
            
            uploaded_images = st.file_uploader(
                "Upload multiple images",
                type=['png', 'jpg', 'jpeg'],
                accept_multiple_files=True,
                help="Upload multiple images for batch prediction"
            )
            
            if uploaded_images and len(uploaded_images) > 0:
                st.success(f"Uploaded {len(uploaded_images)} images")
                
                if st.button("🎯 Batch Predict", type="primary"):
                    with st.spinner("Processing batch predictions..."):
                        try:
                            results = []
                            
                            for i, uploaded_image in enumerate(uploaded_images):
                                image = Image.open(uploaded_image)
                                img_array = np.array(image.resize((224, 224)))
                                
                                if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                                    img_array = img_array / 255.0
                                    img_array = np.expand_dims(img_array, axis=0)
                                    
                                    predictions = st.session_state.model.model.predict(img_array, verbose=0)
                                    predicted_class = np.argmax(predictions[0])
                                    confidence = predictions[0][predicted_class]
                                    
                                    results.append({
                                        'Image': uploaded_image.name,
                                        'Predicted Class': predicted_class,
                                        'Confidence': f"{confidence:.4f}"
                                    })
                            
                            results_df = pd.DataFrame(results)
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Download results
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Results",
                                data=csv,
                                file_name="batch_predictions.csv",
                                mime="text/csv"
                            )
                            
                        except Exception as e:
                            st.error(f"Error during batch prediction: {str(e)}")
    
    def run(self):
        """Main application runner"""
        self.render_header()
        
        # Sidebar configuration
        config = self.render_sidebar()
        
        # Main content tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "🤖 Model Training", "📈 Evaluation", "🔮 Inference"])
        
        with tab1:
            self.render_dataset_section()
        
        with tab2:
            self.render_model_section(config)
        
        with tab3:
            self.render_evaluation_section()
        
        with tab4:
            self.render_inference_section()
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: #666;'>
            <p>🧠 Advanced Transfer Learning Hub | Built with Streamlit & TensorFlow</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    app = TransferLearningUI()
    app.run()
