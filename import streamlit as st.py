import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import os
import requests
from scipy.cluster.vq import kmeans, vq

# ==========================================
# STEP 1: WEB PAGE CONFIGURATION & TITLE
# ==========================================
st.set_page_config(page_title="K-Means Color Palette Extractor", layout="centered")
st.title("📊 K-Means Color Palette Extractor")
st.write("Extract the dominant color footprint from any image using unsupervised machine learning clustering!")

# ==========================================
# STEP 2: DOWNLOAD & LOAD THE SHADE DATASET
# ==========================================
CSV_URL = "https://raw.githubusercontent.com/codebrainz/color-names/master/output/colors.csv"
CSV_FILE = "colors.csv"

# ==========================================
# STEP 2: DOWNLOAD & LOAD THE SHADE DATASET
# ==========================================
CSV_URL = "https://raw.githubusercontent.com/codebrainz/color-names/master/output/colors.csv"
CSV_FILE = "colors.csv"

# 🔴 DELETE FROM HERE...
# ==========================================
# STEP 2: DOWNLOAD & LOAD THE SHADE DATASET
# ==========================================
CSV_FILE = "colors.csv"

@st.cache_data
def load_dataset():
    """Loads a fallback color table to prevent runtime crashes if the web request drops."""
    basic_colors = {
        "color_name": ["Black", "White", "Gray", "Red", "Green", "Blue", "Yellow", "Cyan", "Magenta", "Orange", "Purple", "Pink", "Brown"],
        "hex": ["#000000", "#FFFFFF", "#808080", "#FF0000", "#008000", "#0000FF", "#FFFF00", "#00FFFF", "#FF00FF", "#FFA500", "#800080", "#FFC0CB", "#A52A2A"],
        "R": [0, 255, 128, 255, 0, 0, 255, 0, 255, 255, 128, 255, 165],
        "G": [0, 255, 128, 0, 128, 0, 255, 255, 0, 165, 0, 192, 42],
        "B": [0, 255, 128, 0, 0, 255, 0, 255, 255, 0, 128, 203, 42]
    }
    df = pd.DataFrame(basic_colors)
    
    if not os.path.exists(CSV_FILE):
        try:
            src_url = "https://raw.githubusercontent.com/jonathantneal/color-names/master/color-names.json"
            response = requests.get(src_url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                extended_list = []
                for hex_val, name in data.items():
                    h = hex_val.lstrip('#')
                    if len(h) == 6:
                        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                        extended_list.append([name, hex_val, r, g, b])
                if extended_list:
                    df = pd.DataFrame(extended_list, columns=["color_name", "hex", "R", "G", "B"])
                    df.to_csv(CSV_FILE, index=False)
        except Exception:
            pass
            
    if os.path.exists(CSV_FILE):
        try:
            return pd.read_csv(CSV_FILE)
        except Exception:
            return df
    return df

color_df = load_dataset()

def identify_shade_name(r, g, b):
    """Finds closest color name in database for a calculated cluster centroid."""
    distances = np.sqrt(
        (color_df['R'] - r) ** 2 + 
        (color_df['G'] - g) ** 2 + 
        (color_df['B'] - b) ** 2
    )
    return color_df.loc[distances.idxmin(), 'color_name']
# ==========================================
# STEP 3: SIDEBAR CONTROL PANEL
# ==========================================
# ==========================================
# STEP 3: SIDEBAR CONTROL PANEL
# ==========================================
st.sidebar.header("🎛️ Cluster Configuration")
k_clusters = st.sidebar.slider("Number of Dominant Colors (K):", min_value=2, max_value=10, value=5)

mode = st.sidebar.radio("Choose Input Method:", ("📤 Upload an Image", "📷 Take a Webcam Photo"))
target_image = None

if mode == "📤 Upload an Image":
    uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        target_image = Image.open(uploaded_file).convert("RGB")
elif mode == "📷 Take a Webcam Photo":
    webcam_file = st.camera_input("Snapshot an object")
    if webcam_file is not None:
        target_image = Image.open(webcam_file).convert("RGB")

# ==========================================
# STEP 4: K-MEANS MACHINE LEARNING PIPELINE
# ==========================================
if target_image is not None:
    st.image(target_image, caption="Original Image Source", use_container_width=True)
    
    with st.spinner(f"Running K-Means algorithm (K={k_clusters}) across the pixel array..."):
        # 1. Downsample the image slightly to make clustering lightning fast
        img_small = target_image.copy()
        img_small.thumbnail((150, 150))
        
        # 2. Reshape image from a 2D matrix into a flat list of RGB pixels
        img_array = np.array(img_small, dtype=float)
        pixels = img_array.reshape(-1, 3)
        
        # 3. Execute K-Means algorithm to find cluster centroids
        # centroids represents the center point color coordinates of our clusters
        centroids, variance = kmeans(pixels, k_clusters)
        
        # 4. Map pixels to their closest centroid to count population density
        code, distance = vq(pixels, centroids)
        counts, _ = np.histogram(code, bins=len(centroids))
        total_pixels = map(float, [pixels.shape[0]])
        
        # 5. Sort colors from highest population density to lowest
        sorted_indices = np.argsort(counts)[::-1]
        
    st.markdown("---")
    st.subheader("🎨 Extracted Color Footprint Matrix")
    
    # Render the extracted color palette bricks with density percentages
    for idx in sorted_indices:
        if idx >= len(centroids):
            continue
        r, g, b = map(int, centroids[idx])
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        shade_name = identify_shade_name(r, g, b)
        
        # Calculate how much of the image contains this color cluster family
        percentage = (counts[idx] / len(pixels)) * 100
        
        # Create a horizontal row layout for each color cluster found
        col1, col2 = st.columns([1, 4])
        with col1:
            st.markdown(f"""
            <div style="background-color: {hex_color}; width: 100%; height: 50px; 
            border-radius: 6px; border: 1px solid rgba(0,0,0,0.15); box-shadow: 0px 2px 6px rgba(0,0,0,0.15);">
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"**{shade_name}** ({hex_color}) — **{percentage:.1f}%** of image space")
            st.caption(f"Cluster RGB Vector: `[{r}, {g}, {b}]`") 
