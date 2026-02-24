import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load YOLO model
model = YOLO("yolov8n.pt")  # make sure model file is in same folder

# Simple food details dictionary (you can expand this)
food_info = {
    "pizza": {
        "calories": "266 kcal per slice",
        "description": "Pizza is an Italian dish with cheese and toppings."
    },
    "apple": {
        "calories": "52 kcal per 100g",
        "description": "Apple is a nutritious fruit rich in fiber."
    },
    "banana": {
        "calories": "89 kcal per 100g",
        "description": "Banana is rich in potassium and energy."
    },
    "cake": {
        "calories": "350 kcal per slice",
        "description": "Cake is a sweet baked dessert."
    }
}

st.title("🍽️ Food Plate Detection System")
st.write("Upload an image to detect food items.")

uploaded_file = st.file_uploader("Upload Food Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    st.write("🔍 Detecting food items...")

    results = model(image)

    detected_items = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            detected_items.append((label, conf))

    if detected_items:
        st.success("Food Items Detected!")

        for item, confidence in detected_items:
            st.write(f"### 🍴 {item}")
            st.write(f"Confidence: {confidence:.2f}")

            if item in food_info:
                st.write(f"Calories: {food_info[item]['calories']}")
                st.write(f"Description: {food_info[item]['description']}")
            else:
                st.write("No additional details available.")

            st.write("---")
    else:
        st.warning("No food items detected.")