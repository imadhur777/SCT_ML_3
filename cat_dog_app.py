# cat_dog_ui.py
# pip install streamlit scikit-image opencv-python scikit-learn joblib

import os
import cv2
import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

# -----------------------
# Config
# -----------------------
MODEL_PATH = "cat_dog_svm.pkl"
CATEGORIES = ["cats", "dogs"]
IMG_SIZE = (64, 64)

# -----------------------
# Feature extractor (HOG)
# -----------------------
def extract_hog_features(img, img_size=IMG_SIZE):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        visualize=False,
        feature_vector=True
    )
    return features

# -----------------------
# Model trainer
# -----------------------
def train_model(base_dir):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report

    # collect files
    paths, labels = [], []
    for label, cat in enumerate(CATEGORIES):
        for subset in ["training_set", "test_set"]:
            folder = os.path.join(base_dir, subset, cat)
            for f in os.listdir(folder):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(folder, f))
                    labels.append(label)
    labels = np.array(labels)

    # extract HOG features
    X = []
    for p in paths:
        img = cv2.imread(p)
        if img is None: continue
        feats = extract_hog_features(img)
        X.append(feats)
    X = np.array(X)

    x_train, x_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # build pipeline
    model = Pipeline([
        ("scaler", StandardScaler(with_mean=True)),
        ("pca", PCA(n_components=256, whiten=True, random_state=42)),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"))
    ])

    # train
    model.fit(x_train, y_train)

    # evaluate
    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES, digits=3))

    # save model
    joblib.dump(model, MODEL_PATH)
    return model, acc

# -----------------------
# Streamlit UI
# -----------------------
st.title("🐱🐶 Cat vs Dog Classifier (HOG + SVM)")

base_dir = r"C:\Users\amrit\OneDrive\Desktop\SkillSoft3"

# Load or train model
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    st.success("✅ Loaded pre-trained model")
    acc = None
else:
    st.info("Training model... this may take a few minutes ⏳")
    model, acc = train_model(base_dir)
    st.success(f"✅ Model trained (Accuracy: {acc*100:.2f}%)")

# Upload image
uploaded_file = st.file_uploader("Upload an image of a Cat or Dog", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    # show image
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_column_width=True)

    # extract features + predict
    feats = extract_hog_features(img).reshape(1, -1)
    prediction = model.predict(feats)[0]

    st.subheader(f"🔮 Prediction: **{CATEGORIES[prediction].capitalize()}**")
