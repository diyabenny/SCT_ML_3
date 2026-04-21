# Task 03 - Cats vs Dogs Image Classification using SVM

ML Internship Task 03 | SkillCraft Technology

---

## Objective

Implement a Support Vector Machine (SVM) to classify images of cats and dogs from the Kaggle dataset.

---

## Tech Stack

- Python 3.x
- Scikit-learn
- Scikit-image
- NumPy
- Matplotlib
- tqdm

---

## Approach

Image → Resize (128x128) → Grayscale → CLAHE → HOG Features → StandardScaler → PCA → LinearSVC → Cat / Dog

Steps:
1. Resize images to 128x128 and convert to grayscale
2. Apply CLAHE for contrast enhancement
3. Extract HOG features (21,168 per image)
4. Normalize using StandardScaler
5. Reduce dimensions using PCA (200 components)
6. Train LinearSVC (SVM) classifier
7. Evaluate with Accuracy, Precision, Recall, F1-Score

---

## Model Performance

- Accuracy  : 73.62%
- Precision : 0.74
- Recall    : 0.74
- F1-Score  : 0.73

Confusion Matrix:
- Cats correctly classified : 290 / 400
- Dogs correctly classified : 299 / 400

PCA Component Search Results:
- PCA = 200 → 73.62% (Best)
- PCA = 300 → 72.50%
- PCA = 400 → 71.88%
- PCA = 500 → 71.25%

---

## How to Run

1. Clone the repository
```
git clone https://github.com/yourusername/Task03-SVM-CatsVsDogs.git
cd Task03-SVM-CatsVsDogs
```

2. Install dependencies
```
pip install -r requirements.txt
```

3. Download the dataset from Kaggle
https://www.kaggle.com/datasets/tongpython/cat-and-dog
Place it inside the dataset/ folder.

4. Run the classifier
```
python svm_classifier.py
```

---

## Output Files

- confusion_matrix.png     → True vs predicted labels
- performance_metrics.png  → Precision, Recall, F1 per class
- pca_search.png           → PCA components vs accuracy graph
- results.txt              → Full classification report

---

## Key Learnings

- HOG features effectively capture edges and shapes for image classification
- PCA reduces noise and speeds up SVM training significantly
- Parallel image loading using ThreadPoolExecutor improved speed by 3x
- 200 PCA components was the optimal value
- SVM achieves ~73% accuracy on image data which is the known benchmark

---

## Dataset

https://www.kaggle.com/datasets/tongpython/cat-and-dog

---

## Author

Diya Benny
ML Intern at SkillCraft Technology

