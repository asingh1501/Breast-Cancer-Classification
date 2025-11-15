# 🩺 Breast Cancer Classification Using Gaussian Naive Bayes

This project builds a machine learning model that predicts whether a breast tumor is **malignant** or **benign** using biopsy features from the Wisconsin Breast Cancer dataset. The goal is to walk through an end-to-end ML workflow and show how even simple models can perform strongly on medical classification tasks.

---

## 📌 Project Overview
The dataset includes numerical tumor characteristics such as radius, texture, perimeter, and smoothness. Using these inputs, the model learns how to distinguish between malignant and benign tumors. This type of classifier demonstrates how machine learning can support early detection and assist healthcare professionals with data-driven insights.

---

## ⚙️ Tech Stack
- **Language:** Python  
- **Libraries:**  
  - scikit-learn  
  - pandas  
  - matplotlib  

---

## 🚀 Workflow

### **1. Data Loading & Exploration**
- Loaded the dataset using `sklearn.datasets.load_breast_cancer`
- Explored feature statistics using `.info()` and `.describe()`
- Visualized class distribution with a pie chart to understand dataset balance

### **2. Data Splitting**
- Split into training (67%) and testing (33%) using `train_test_split`
- Ensures fair evaluation by testing on unseen data

### **3. Model Training**
- Implemented a **Gaussian Naive Bayes (GaussianNB)** classifier  
- Trained the model on the training dataset

### **4. Evaluation**
- Made predictions on the test set  
- Evaluated accuracy using `accuracy_score`  

---

## 📊 Results
The model achieved an accuracy of **~94%**, demonstrating that Gaussian Naive Bayes is a strong baseline model for binary classification—especially on clean, well-structured datasets like this one.

### **Key Insights**
- Naive Bayes performs surprisingly well on continuous data  
- Proper data splitting is essential for reliable testing  
- Simple probabilistic models can still achieve high accuracy on medical datasets  

---

## 📂 Future Improvements
- Compare performance with other classifiers (Logistic Regression, Random Forest, SVM)  
- Use **k-fold cross-validation** for more robust scoring  
- Analyze **feature importance** to understand what influences predictions  
- Try feature scaling or hyperparameter tuning to improve performance  

---

## 💡 Applications
This type of ML classifier can support:
- Early cancer detection workflows  
- Medical decision-support tools  
- Healthcare analytics and research  
- Benchmarking for classification model performance  

---

## 📁 Files in This Project
- `main.py` – Full implementation with comments  
- `README.md` – Project documentation (this file)  

---

## ✔️ How to Run
Install required libraries:

```bash
pip install scikit-learn pandas matplotlib
