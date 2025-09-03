import streamlit as st
import pickle
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models
import requests

# ---------------------------
# Load your trained Rabbit/Panda model
# ---------------------------
model = pickle.load(open("rabbit_panda_model.pkl", "rb"))

# ---------------------------
# Load pre-trained MobileNetV2 model for pre-check
# ---------------------------
imagenet_model = models.mobilenet_v2(pretrained=True)
imagenet_model.eval()

# Fetch ImageNet labels directly (no file needed)
labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
imagenet_labels_list = requests.get(labels_url).text.strip().split("\n")
imagenet_labels = {idx: label for idx, label in enumerate(imagenet_labels_list)}

# Preprocessing for MobileNetV2
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🐰🐼 Rabbit vs Panda Image Classifier with Pre-Check")
st.markdown("Only Rabbit and Panda images are allowed. Others will be rejected immediately.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # Step 1: Pre-check using MobileNetV2
    input_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        outputs = imagenet_model(input_tensor)
    _, predicted_idx = outputs.max(1)
    label = imagenet_labels[predicted_idx.item()].strip().lower()

    # Check if label contains rabbit or panda
    if not ("rabbit" in label or "hare" in label or "panda" in label):
        st.error(f"❌ This image seems to be a '{label}'. Please upload only Rabbit or Panda images.")
        st.stop()

    # Step 2: Process with your trained model
    img_array = np.array(image)
    try:
        gray_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    except:
        st.error("❌ Unable to process image. Please upload a valid Rabbit or Panda photo.")
        st.stop()

    resized_img = cv2.resize(gray_img, (64, 64))
    flat_data = resized_img.flatten().reshape(1, -1)

    probabilities = model.predict_proba(flat_data)[0]
    confidence = np.max(probabilities)
    prediction = np.argmax(probabilities)

    threshold = 0.80  # Confidence threshold
    class_names = ['Rabbit', 'Panda']

    if confidence >= threshold:
        st.success(f"### Prediction: {class_names[prediction]} ({confidence:.2f} confidence)")
    else:
        st.error("❌ This image is not recognized as a Rabbit or Panda. Please upload a valid Rabbit or Panda photo.")
        st.stop()
