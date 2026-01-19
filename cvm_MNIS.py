import os
import struct
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC  # Dùng RBF kernel thay vì Linear
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib


DATA_DIR = "home/phuc/Downloads/mnist-dataset"
MODEL_PATH = "mnist_hog_svm_model.pkl"

# Tham số HOG TỐI ƯU
HOG_ORIENTATIONS = 9
HOG_PIX_PER_CELL = (4, 4)  # Nhỏ hơn (7,7) → chi tiết hơn
HOG_CELL_PER_BLOCK = (2, 2)

# SVM config
USE_RBF_KERNEL = True  # True = SVC RBF (chậm nhưng chính xác), False = LinearSVC
TRAIN_SUBSET = 60000   # Dùng full 60k, hoặc giảm xuống 20000 nếu máy yếu

def read_images(path):
    with open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(n, rows, cols)

def read_labels(path):
    with open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)

def load_mnist(data_dir):
    X_train = read_images(os.path.join(data_dir, "train-images-idx3-ubyte"))
    y_train = read_labels(os.path.join(data_dir, "train-labels-idx1-ubyte"))
    X_test  = read_images(os.path.join(data_dir, "t10k-images-idx3-ubyte"))
    y_test  = read_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte"))
    return X_train, y_train, X_test, y_test

def preprocess_image(img):
    """Chuẩn hóa ảnh MNIST"""
    # Normalize về [0, 1]
    img = img.astype(np.float32) / 255.0
    return img

def extract_hog_batch(images):
    print(f"Trích xuất HOG với orientations={HOG_ORIENTATIONS}, "
          f"pix_per_cell={HOG_PIX_PER_CELL}, cell_per_block={HOG_CELL_PER_BLOCK}")
    
    feats = []
    total = len(images)
    for i, img in enumerate(images):
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{total} ({(i+1)/total*100:.1f}%)")
        
        # Tiền xử lý
        img = preprocess_image(img)
        
        # HOG
        fd = hog(
            img,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIX_PER_CELL,
            cells_per_block=HOG_CELL_PER_BLOCK,
            visualize=False,
            feature_vector=True
        )
        feats.append(fd)
    
    return np.array(feats, dtype=np.float32)


if __name__ == "__main__":
    print("="*70)
    print(" "*15 + "MNIST HOG+SVM TRAINING (OPTIMIZED)")
    print("="*70)
    
    # Load
    print("\n[1/6] Loading MNIST...")
    X_train, y_train, X_test, y_test = load_mnist(DATA_DIR)
    print(f"✓ Train: {X_train.shape}, Test: {X_test.shape}")
    # Giới hạn train set nếu cần (để nhanh)
    if TRAIN_SUBSET < len(X_train):
        print(f"\n⚠️  Chỉ dùng {TRAIN_SUBSET} samples để train (tăng tốc)")
        X_train = X_train[:TRAIN_SUBSET]
        y_train = y_train[:TRAIN_SUBSET]
    
    # HOG train
    print("\n[2/6] Extracting HOG (train)...")
    Xtr_hog = extract_hog_batch(X_train)
    print(f"✓ Train HOG: {Xtr_hog.shape}")
    
    # HOG test
    print("\n[3/6] Extracting HOG (test)...")
    Xte_hog = extract_hog_batch(X_test)
    print(f"✓ Test HOG: {Xte_hog.shape}")
    
    # Chuẩn hóa + Train
    print("\n[4/6] Training SVM...")
    
    if USE_RBF_KERNEL:
        print("  → Kernel: RBF (chính xác cao hơn, chậm hơn)")
        clf = SVC(
            C=10.0,
            kernel='rbf',
            gamma='scale',
            cache_size=500,
            verbose=True
        )
        model = make_pipeline(StandardScaler(), clf)
    else:
        print("  → Kernel: Linear (nhanh hơn)")
        from sklearn.svm import LinearSVC
        clf = LinearSVC(C=5.0, max_iter=5000, random_state=42, verbose=1)
        model = make_pipeline(StandardScaler(), clf)
    
    model.fit(Xtr_hog, y_train)
    print("✓ Training done!")
    
    # Eval
    print("\n[5/6] Evaluating...")
    ytr_pred = model.predict(Xtr_hog)
    yte_pred = model.predict(Xte_hog)
    
    train_acc = accuracy_score(y_train, ytr_pred)
    test_acc = accuracy_score(y_test, yte_pred)
    
    print("\n" + "="*70)
    print(" "*25 + "📊 RESULTS")
    print("="*70)
    print(f"Train Accuracy: {train_acc*100:.2f}%")
    print(f"Test  Accuracy: {test_acc*100:.2f}%")
    print("="*70)
    
    print("\nDetailed Report (Test):")
    print(classification_report(y_test, yte_pred))
    
    # Save
    print(f"\n[6/6] Saving model to {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)
    print("✓ Model saved!")
    
    print("\n" + "="*70)
    print(" "*20 + "✅ TRAINING COMPLETE!")
    print("="*70)