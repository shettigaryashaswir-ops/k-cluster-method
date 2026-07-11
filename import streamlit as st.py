import streamlit as st
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

st.set_page_config(page_title="K-Means Color Detector", layout="centered")

st.title("🎨 K-Means Color Detector")
st.write("Upload an image to extract its dominant colors using the K-Means algorithm.")

# Number of clusters
k = st.sidebar.slider("Number of Dominant Colors (K)", 2, 10, 5)

# Upload image
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Resize image for faster processing
    img = image.resize((200, 200))

    # Convert image to NumPy array
    img_array = np.array(img)

    # Reshape image into pixels
    pixels = img_array.reshape((-1, 3))

    # Apply K-Means
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(pixels)

    # Cluster centers
    colors = kmeans.cluster_centers_.astype(int)

    # Labels
    labels = kmeans.labels_

    # Count pixels in each cluster
    counts = np.bincount(labels)

    # Calculate percentages
    percentages = counts / counts.sum() * 100

    # Sort by percentage
    sorted_idx = np.argsort(percentages)[::-1]

    st.subheader("Dominant Colors")

    for idx in sorted_idx:

        r, g, b = colors[idx]

        hex_code = "#{:02X}{:02X}{:02X}".format(r, g, b)

        col1, col2 = st.columns([1, 4])

        with col1:
            st.markdown(
                f"""
                <div style="
                    width:100%;
                    height:60px;
                    background-color:{hex_code};
                    border:2px solid black;
                    border-radius:8px;">
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.write(f"**RGB:** ({r}, {g}, {b})")
            st.write(f"**HEX:** {hex_code}")
            st.write(f"**Percentage:** {percentages[idx]:.2f}%")
