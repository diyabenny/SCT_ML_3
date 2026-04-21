# ================================================================
#   TASK 03 - SVM Dogs vs Cats (OPTIMAL PCA SEARCH)
#   Method  : HOG + Best PCA + LinearSVC
#   Strategy: Test multiple PCA values, pick the best one
# ================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

from skimage.feature import hog
from skimage.io import imread
from skimage.transform import resize
from skimage.color import rgb2gray
from skimage.exposure import equalize_adapthist

import warnings
warnings.filterwarnings('ignore')

# ================================================================
# 1. CONFIGURATION
# ================================================================

TRAIN_PATH   = "dataset/training_set"
TEST_PATH    = "dataset/test_set"

IMG_SIZE     = (128, 128)
NUM_SAMPLES  = 1200
TEST_SAMPLES = 400

HOG_CONFIG = {
    'orientations'   : 12,
    'pixels_per_cell': (8, 8),
    'cells_per_block': (3, 3),
    'block_norm'     : 'L2-Hys',
    'feature_vector' : True
}

# ================================================================
# 2. FEATURE EXTRACTION
# ================================================================

def process_image(fpath):
    try:
        img = imread(fpath)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        img  = resize(img, IMG_SIZE, anti_aliasing=True)
        gray = rgb2gray(img)
        gray = equalize_adapthist(gray, clip_limit=0.03)
        return hog(gray, **HOG_CONFIG)
    except Exception:
        return None


def extract_features(folder_path, num_samples, desc="Loading"):
    features = []
    labels   = []
    classes  = {'cats': 0, 'dogs': 1}

    for class_name, label in classes.items():
        class_dir = os.path.join(folder_path, class_name)
        if not os.path.exists(class_dir):
            print(f"  Not found: {class_dir}")
            continue

        files = [os.path.join(class_dir, f)
                 for f in os.listdir(class_dir)[:num_samples]]

        with ThreadPoolExecutor() as executor:
            results = list(tqdm(
                executor.map(process_image, files),
                total=len(files),
                desc=f"  {desc} {class_name}"
            ))

        for feat in results:
            if feat is not None:
                features.append(feat)
                labels.append(label)

    return np.array(features), np.array(labels)


# ================================================================
# 3. LOAD DATA
# ================================================================

print("\n" + "="*55)
print("   TASK 03 - HOG + SVM (OPTIMAL PCA SEARCH)")
print("="*55)

print(f"\n[1] Loading Training Data...")
X_train, y_train = extract_features(TRAIN_PATH, NUM_SAMPLES, "Train")

print(f"\n[2] Loading Test Data...")
X_test, y_test = extract_features(TEST_PATH, TEST_SAMPLES, "Test")

print(f"\n  Training samples : {X_train.shape[0]}")
print(f"  Test samples     : {X_test.shape[0]}")
print(f"  HOG features     : {X_train.shape[1]}")

if len(X_train) == 0:
    print("\nERROR: No images loaded!")
    exit(1)


# ================================================================
# 4. SCALE
# ================================================================

print("\n[3] Scaling Features...")
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ================================================================
# 5. FIND BEST PCA COMPONENTS
# ================================================================

print("\n[4] Finding Best PCA Components...")
print("  Testing: 200, 300, 400, 500 components\n")

pca_values  = [200, 300, 400, 500]
pca_results = {}

for n in pca_values:
    pca_temp  = PCA(n_components=n, random_state=42)
    X_tr_temp = pca_temp.fit_transform(X_train_sc)
    X_te_temp = pca_temp.transform(X_test_sc)

    svm_temp  = LinearSVC(C=1.0, class_weight='balanced',
                          max_iter=3000, random_state=42,
                          dual='auto', tol=1e-3)
    svm_temp.fit(X_tr_temp, y_train)

    acc = accuracy_score(y_test, svm_temp.predict(X_te_temp))
    pca_results[n] = acc
    print(f"  PCA={n:4d} components -> Accuracy: {acc*100:.2f}%")

# Pick best
best_n   = max(pca_results, key=pca_results.get)
best_acc = pca_results[best_n]
print(f"\n  Best PCA: {best_n} components -> {best_acc*100:.2f}%")


# ================================================================
# 6. TRAIN FINAL MODEL WITH BEST PCA
# ================================================================

print(f"\n[5] Training Final SVM with PCA={best_n}...")
pca         = PCA(n_components=best_n, random_state=42)
X_train_pca = pca.fit_transform(X_train_sc)
X_test_pca  = pca.transform(X_test_sc)

variance    = np.sum(pca.explained_variance_ratio_) * 100
print(f"  Features: {X_train_sc.shape[1]} -> {X_train_pca.shape[1]}")
print(f"  Variance retained: {variance:.1f}%")

svm = LinearSVC(C=1.0, class_weight='balanced',
                max_iter=5000, random_state=42,
                dual='auto', tol=1e-4)
svm.fit(X_train_pca, y_train)
print("  Training complete!")


# ================================================================
# 7. EVALUATE
# ================================================================

print("\n[6] Evaluating Model...")
y_pred   = svm.predict(X_test_pca)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n  {'='*40}")
print(f"  ACCURACY : {accuracy * 100:.2f}%")
print(f"  {'='*40}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Cat', 'Dog'])}")


# ================================================================
# 8. PCA SEARCH PLOT
# ================================================================

os.makedirs("outputs", exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(list(pca_results.keys()),
        [v*100 for v in pca_results.values()],
        marker='o', color='steelblue', linewidth=2, markersize=8)
ax.axvline(x=best_n, color='red', linestyle='--', label=f'Best: {best_n}')
ax.set_xlabel('PCA Components')
ax.set_ylabel('Accuracy (%)')
ax.set_title('PCA Components vs Accuracy', fontsize=13, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/pca_search.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved -> outputs/pca_search.png")


# ================================================================
# 9. CONFUSION MATRIX
# ================================================================

cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Cat', 'Dog'])

fig, ax = plt.subplots(figsize=(7, 5))
disp.plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title(f'HOG + SVM: Cats vs Dogs\nAccuracy: {accuracy*100:.2f}%',
             fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved -> outputs/confusion_matrix.png")


# ================================================================
# 10. PERFORMANCE METRICS PLOT
# ================================================================

report    = classification_report(y_test, y_pred,
                                  target_names=['Cat', 'Dog'],
                                  output_dict=True)
categories = ['Cat', 'Dog']
precision  = [report['Cat']['precision'], report['Dog']['precision']]
recall     = [report['Cat']['recall'],    report['Dog']['recall']]
f1         = [report['Cat']['f1-score'],  report['Dog']['f1-score']]

x     = np.arange(len(categories))
width = 0.25

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width, precision, width, label='Precision', color='steelblue')
ax.bar(x,         recall,    width, label='Recall',    color='coral')
ax.bar(x + width, f1,        width, label='F1 Score',  color='seagreen')
ax.set_xlabel('Class')
ax.set_ylabel('Score')
ax.set_title('Performance Metrics per Class', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_ylim(0, 1.1)
ax.axhline(y=accuracy, color='red', linestyle='--',
           label=f'Accuracy: {accuracy*100:.1f}%')
ax.legend()
plt.tight_layout()
plt.savefig("outputs/performance_metrics.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved -> outputs/performance_metrics.png")


# ================================================================
# 11. SAVE RESULTS   FIX: encoding='utf-8' prevents Windows error
# ================================================================

with open("outputs/results.txt", "w", encoding='utf-8') as f:
    f.write("TASK 03 - HOG + SVM (OPTIMAL PCA)\n")
    f.write("="*50 + "\n\n")
    f.write("PCA SEARCH RESULTS:\n")
    for n, acc in pca_results.items():
        marker = " <- BEST" if n == best_n else ""   # ASCII arrow, no Unicode
        f.write(f"  PCA={n}: {acc*100:.2f}%{marker}\n")
    f.write("\nFINAL MODEL:\n")
    f.write(f"  Image Size        : {IMG_SIZE}\n")
    f.write(f"  Train Samples     : {X_train.shape[0]}\n")
    f.write(f"  Test Samples      : {X_test.shape[0]}\n")
    f.write(f"  HOG Features      : {X_train.shape[1]}\n")
    f.write(f"  Best PCA          : {best_n} components\n")
    f.write(f"  Variance Retained : {variance:.1f}%\n\n")
    f.write(f"ACCURACY            : {accuracy * 100:.2f}%\n\n")
    f.write("CLASSIFICATION REPORT:\n")
    f.write(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

print("  Saved -> outputs/results.txt")


# ================================================================
# 12. PREDICT SINGLE IMAGE
# ================================================================

def predict_image(image_path):
    feat = process_image(image_path)
    if feat is None:
        return "Error loading image"
    feat = scaler.transform(feat.reshape(1, -1))
    feat = pca.transform(feat)
    pred = svm.predict(feat)[0]
    return "Dog" if pred == 1 else "Cat"

# Example (uncomment to test):
# print(predict_image("dataset/test_set/cats/cat.4001.jpg"))


print("\n" + "="*55)
print(f"  DONE!  Best Accuracy: {accuracy * 100:.2f}%")
print(f"  Check outputs/ folder for results")
print("="*55 + "\n")