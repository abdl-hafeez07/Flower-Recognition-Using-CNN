import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="FloraAI - Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling (Glassmorphism & Elegant Typography) ---
st.markdown("""
<style>
    /* Main Background & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0d0e15 0%, #1a1c29 100%);
        color: #f1f1f1;
    }
    
    /* Header/Hero Style */
    .hero-container {
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.15) 0%, rgba(168, 85, 247, 0.15) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 30px;
        margin-bottom: 25px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(45deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: #9ca3af;
        font-weight: 300;
    }
    
    /* Elegant Info Card */
    .info-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        backdrop-filter: blur(5px);
    }
    
    /* Prediction Output Display */
    .prediction-header {
        font-size: 1.2rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #a78bfa;
        margin-bottom: 10px;
        font-weight: 600;
    }
    
    .prediction-value {
        font-size: 3rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 10px;
        text-shadow: 0 0 20px rgba(139, 92, 246, 0.4);
    }
    
    .confidence-badge {
        display: inline-block;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 6px 16px;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    
    /* Footer Style */
    .footer {
        text-align: center;
        margin-top: 50px;
        color: #6b7280;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# --- App State & Caching ---
MODEL_PATH = "Model/flower_recognition_efficientnet.keras"
CLASS_NAMES = ['Daisy 🌼', 'Dandelion 🌾', 'Rose 🌹', 'Sunflower 🌻', 'Tulip 🌷']
FLOWER_DETAILS = {
    'Daisy 🌼': "Bellis perennis, the common daisy, is a European species of the family Asteraceae. They represent purity and innocence.",
    'Dandelion 🌾': "Taraxacum officinale is a herbaceous perennial plant. They are famous for their seeds that fly with the wind.",
    'Rose 🌹': "A woody perennial flowering plant of the genus Rosa. They are globally renowned symbols of love and beauty.",
    'Sunflower 🌻': "Helianthus annuus is a tall annual plant known for its bright yellow flower head that faces the sun.",
    'Tulip 🌷': "Tulipa is a genus of spring-blooming perennial herbaceous bulbiferous geophytes. They represent deep, perfect love."
}

@st.cache_resource
def load_classification_model():
    """Loads the compiled Keras model and caches it."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at `{MODEL_PATH}`. Please verify its path.")
        return None
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load the model
with st.spinner("Initializing Deep Learning Model (EfficientNetB0)..."):
    model = load_classification_model()

# --- Sidebar UI ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #818cf8;'>Model Specs</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Model Metadata Cards
    st.markdown("""
    <div class="info-card">
        <h4 style="margin: 0; color: #f3f4f6;">Architecture</h4>
        <p style="margin: 5px 0 0 0; color: #9ca3af; font-size: 0.9rem;">EfficientNetB0 + Dense Head</p>
    </div>
    <div class="info-card">
        <h4 style="margin: 0; color: #f3f4f6;">Input Size</h4>
        <p style="margin: 5px 0 0 0; color: #9ca3af; font-size: 0.9rem;">224 × 224 × 3 (RGB)</p>
    </div>
    <div class="info-card">
        <h4 style="margin: 0; color: #f3f4f6;">Target Classes</h4>
        <p style="margin: 5px 0 0 0; color: #9ca3af; font-size: 0.9rem;">Daisy, Dandelion, Rose, Sunflower, Tulip</p>
    </div>
    <div class="info-card">
        <h4 style="margin: 0; color: #f3f4f6;">Model Size</h4>
        <p style="margin: 5px 0 0 0; color: #9ca3af; font-size: 0.9rem;">~29.5 MB</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.info("Built with TensorFlow, Keras, and Streamlit.")

# --- Main Page UI ---
st.markdown("""
<div class="hero-container">
    <div class="hero-title">FloraAI - Flower Classifier</div>
    <div class="hero-subtitle">Upload a flower image to predict its species using an EfficientNetB0 CNN model</div>
</div>
""", unsafe_allow_html=True)

# Layout for columns
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("### 📤 Upload Flower Image")
    uploaded_file = st.file_uploader(
        "Choose an image file...", 
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        try:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
        except Exception as e:
            st.error(f"Error opening image: {e}")
    else:
        # Default placeholder/guidance card
        st.markdown("""
        <div class="info-card" style="text-align: center; padding: 50px 20px; border: 2px dashed rgba(255, 255, 255, 0.1);">
            <p style="font-size: 1.2rem; color: #9ca3af;">Drag & drop or browse a flower image to start classification.</p>
            <p style="font-size: 0.9rem; color: #6b7280;">Supports JPG, JPEG, or PNG formats</p>
        </div>
        """, unsafe_allow_html=True)

with col_right:
    st.markdown("### 📊 Classification Output")
    
    if uploaded_file is not None and model is not None:
        try:
            # Process & Preprocess Image
            with st.spinner("Processing image and running inference..."):
                # Open image and ensure RGB mode
                image_rgb = Image.open(uploaded_file).convert('RGB')
                
                # Resize to target size (224, 224)
                image_resized = image_rgb.resize((224, 224))
                
                # Convert to numpy array
                img_array = np.array(image_resized, dtype=np.float32)
                
                # Expand dimensions to create batch: (1, 224, 224, 3)
                img_array = np.expand_dims(img_array, axis=0)
                
                # Perform inference
                predictions = model.predict(img_array)
                probabilities = tf.nn.softmax(predictions[0]).numpy()
                
                # Get predicted index
                predicted_idx = np.argmax(probabilities)
                predicted_class = CLASS_NAMES[predicted_idx]
                confidence = probabilities[predicted_idx] * 100
                
            # --- Rendering Output Cards ---
            st.markdown(f"""
            <div class="info-card" style="background: rgba(99, 102, 241, 0.05); border-color: rgba(99, 102, 241, 0.2);">
                <div class="prediction-header">Primary Prediction</div>
                <div class="prediction-value">{predicted_class}</div>
                <div class="confidence-badge">Confidence: {confidence:.2f}%</div>
                <p style="margin-top: 15px; color: #d1d5db; font-size: 0.95rem; line-height: 1.5;">
                    <strong>About:</strong> {FLOWER_DETAILS[predicted_class]}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # --- Probability Chart ---
            st.markdown("#### Probability Distribution")
            
            # Formatting class names and percentages for the chart
            labels = [c.split(" ")[0] for c in CLASS_NAMES]
            probs_rounded = [float(p * 100) for p in probabilities]
            
            fig = go.Figure(go.Bar(
                x=probs_rounded,
                y=labels,
                orientation='h',
                marker=dict(
                    color=probs_rounded,
                    colorscale=[[0, '#312e81'], [0.5, '#4f46e5'], [1.0, '#a78bfa']],
                    line=dict(color='rgba(255, 255, 255, 0.2)', width=1)
                ),
                text=[f"{p:.1f}%" for p in probs_rounded],
                textposition='auto',
                textfont=dict(color='white', family='Outfit')
            ))
            
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(
                    title="Probability (%)", 
                    gridcolor='rgba(255,255,255,0.05)', 
                    color='#9ca3af',
                    range=[0, 100]
                ),
                yaxis=dict(
                    autorange="reversed",
                    color='#9ca3af'
                ),
                margin=dict(l=10, r=10, t=10, b=10),
                height=220,
                font=dict(family="Outfit")
            )
            
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
        except Exception as e:
            st.error(f"An error occurred during inference: {e}")
            st.exception(e)
    else:
        if model is None:
            st.warning("⚠️ Model is not loaded. Please make sure the model file exists in `Model/flower_recognition_efficientnet.keras`.")
        else:
            st.info("ℹ️ Upload a flower image on the left to see the classification output and probability distribution.")

# --- Footer ---
st.markdown("""
<div class="footer">
    <p>FloraAI Classifier &bull; Powered by Streamlit & TensorFlow &bull; Designed for Flower Recognition</p>
</div>
""", unsafe_allow_html=True)
