# svm_hog_pca_rbf.py
# pip install scikit-image opencv-python scikit-learn

import os, random, numpy as np, cv2, matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, GridSearchCV

BASE_DIR = r"C:\Users\amrit\OneDrive\Desktop\SkillSoft3"
CATEGORIES = ["cats", "dogs"]
IMG_SIZE = (64, 64)            # increase to (96,96) for a bit more accuracy (slower)
USE_GRIDSEARCH = False         # set True to try a tiny grid (slower but can add a few points)

def list_images(root, subset):
    """Return (paths, labels) from subset: 'training_set' or 'test_set'."""
    paths, labels = [], []
    for label, cat in enumerate(CATEGORIES):
        folder = os.path.join(root, subset, cat)
        if not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(folder, f))
                labels.append(label)
    return paths, np.array(labels, dtype=np.int64)

def extract_hog_features(paths, img_size=IMG_SIZE):
    X = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # HOG (grayscale): robust to lighting, focuses on shape/edges
        feats = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            visualize=False,
            feature_vector=True
        )
        X.append(feats)
    return np.array(X, dtype=np.float32)

def main():
    # ----- Load file lists -----
    train_paths, y_train = list_images(BASE_DIR, "training_set")
    test_paths,  y_test  = list_images(BASE_DIR, "test_set")

    print(f"Train images: {len(train_paths)} | Test images: {len(test_paths)}")
    if len(train_paths) == 0 or len(test_paths) == 0:
        raise RuntimeError("Could not find images. Check BASE_DIR and folder names.")

    # (Optional) downsample if training is too slow:
    # keep = 6000
    # if len(train_paths) > keep:
    #     idx = np.random.choice(len(train_paths), keep, replace=False)
    #     train_paths = [train_paths[i] for i in idx]
    #     y_train = y_train[idx]

    # ----- Feature extraction (HOG) -----
    print("Extracting HOG features for train...")
    X_train = extract_hog_features(train_paths)
    print("Extracting HOG features for test...")
    X_test  = extract_hog_features(test_paths)

    # Align labels with any skipped unreadable images:
    y_train = y_train[:len(X_train)]
    y_test  = y_test[:len(X_test)]

    print(f"Feature shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")

    # ----- Build pipeline: Scale -> PCA -> RBF SVM -----
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True)),
        ("pca", PCA(n_components=256, whiten=True, random_state=42)),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"))
    ])

    if USE_GRIDSEARCH:
        # Tiny grid—keeps time reasonable
        params = {
            "pca__n_components": [128, 256],
            "svm__C": [3, 10],
            "svm__gamma": ["scale", 0.003, 0.001]
        }
        print("Running GridSearchCV (this may take longer)...")
        gs = GridSearchCV(pipe, params, cv=3, n_jobs=-1, verbose=1)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        print("Best params:", gs.best_params_)
    else:
        print("Training SVM (RBF) with PCA=256...")
        model = pipe.fit(X_train, y_train)

    # ----- Evaluation on true test set -----
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Test Accuracy: {acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES, digits=3))

    # Confusion matrix (helps see which class is struggling)
    try:
        disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CATEGORIES, cmap="Blues")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.show()
    except Exception:
        pass

    # ----- Try a random test image & show prediction -----
    if len(test_paths) > 0:
        rp = random.choice(test_paths)
        print("Sample test image:", rp)
        img = cv2.imread(rp)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(img_rgb); plt.axis("off"); plt.title("Sample Test Image"); plt.show()

            feats = extract_hog_features([rp])
            pred = model.predict(feats)[0]
            print("Prediction:", CATEGORIES[pred])

if __name__ == "__main__":
    np.random.seed(42)
    main()
