# 🧬 Breast Cancer Prediction using Machine Learning

This project focuses on predicting whether a breast tumor is **malignant** or **benign** using machine learning techniques.  
The model is trained on the **Breast Cancer Wisconsin (Diagnostic) Dataset** and compares **K-Nearest Neighbors (KNN)** with **XGBoost**, achieving up to **98% accuracy**.

---

## 📌 Dataset

- **Source:** Breast Cancer Wisconsin (Diagnostic) Dataset
- **Samples:** 569
- **Features:** 30 numeric features describing tumor characteristics
- **Target:**  
  - `0` → Malignant  
  - `1` → Benign  

Each sample represents measurements extracted from a digitized image of a breast mass.

---

## ⚙️ Machine Learning Pipeline

The project follows a **proper ML workflow**:

1. Data loading & column naming
2. Train–test split
3. Feature scaling using `StandardScaler`
4. Handling class imbalance with **SMOTE**
5. Model training
   - K-Nearest Neighbors (baseline)
   - XGBoost (final model)
6. Model evaluation using accuracy and confusion matrix
7. Manual testing with new samples

---

## 🚀 Models Used

### 🔹 K-Nearest Neighbors (KNN)
- Distance-based classifier
- Sensitive to feature scaling
- Used to understand bias–variance tradeoff

### 🔹 XGBoost (Final Model)
- Gradient boosting algorithm
- Handles non-linearity and feature interactions better
- Achieved **~98% accuracy**, improving performance over KNN

---

## 📊 Results

| Model | Accuracy |
|------|----------|
| KNN | ~96% |
| XGBoost | **~98%** |

> XGBoost improved performance by ~2% over KNN.

---

## 🧪 Manual Prediction Example

The model can also predict on manually provided tumor measurements after scaling using the trained scaler.

```python
scaled_sample = scaler.transform(manual_sample)
prediction = model.predict(scaled_sample)
