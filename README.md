# Breast Cancer Classification

Classifies tumors as **malignant** or **benign** using the Wisconsin Breast Cancer dataset, comparing **Logistic Regression** and **Random Forest Classifier**.

## Dataset
The built-in scikit-learn Breast Cancer Wisconsin (Diagnostic) dataset - 569 samples, 30 numeric features describing cell nuclei characteristics from digitized images.

## Approach
1. Exploratory Data Analysis: class distribution, correlation of top features with diagnosis
2. Train/test split (80/20, stratified) and feature scaling
3. Model training: Logistic Regression and Random Forest Classifier
4. Evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC
5. Feature importance analysis

## Results

| Model                | Accuracy | Precision | Recall | F1   |
|------------------------|----------|-----------|--------|------|
| Logistic Regression     | 98.2%    | 0.986     | 0.986  | 0.986|
| Random Forest           | 95.6%    | 0.959     | 0.972  | 0.966|

Logistic Regression achieved the strongest performance on this dataset, with an AUC close to 1.0.

## How to Run
```bash
pip install -r requirements.txt
python breast_cancer_classification.py
```

Outputs (plots + metrics CSV) are saved to the `outputs/` folder.

## Tech Stack
Python, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn

## Author
Harish Ojha
