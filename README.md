# Diabetes Prediction using Machine Learning

A machine learning project built during my **AI/ML internship at InternPe**, predicting whether a patient is likely to have diabetes based on diagnostic health measurements.

## Dataset

[Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — 768 patient records with 8 diagnostic features (Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age) and a binary target (`Outcome`: 1 = diabetic, 0 = not diabetic).

## 🔍 Project Workflow

1. **Exploratory Data Analysis** — class distribution, feature histograms, correlation heatmap
2. **Data Cleaning** — biologically invalid zero values (in Glucose, Blood Pressure, Skin Thickness, Insulin, BMI) treated as missing and imputed with the median
3. **Preprocessing** — train/test split (stratified), feature scaling with `StandardScaler`
4. **Modeling** — trained and compared three classifiers:
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Random Forest
5. **Evaluation** — accuracy, precision, recall, F1-score, and confusion matrix

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

## Files

| File | Description |
|---|---|
| `Diabetes_Prediction_ML.ipynb` | Full notebook — EDA, cleaning, model training, evaluation |
| `diabetes_cleaned.csv` | Cleaned dataset used for training |

## How to Run

```bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook Diabetes_Prediction_ML.ipynb
```

## Results

All three models were evaluated on a held-out test set (20% of the data). The notebook includes a full comparison chart and confusion matrix for the best-performing model. Glucose, BMI, and Age emerged as the strongest predictors of diabetes.

## About

This project was completed as part of my Data Science / AI-ML internship with **InternPe**, focused on applying supervised classification techniques to a real-world healthcare dataset.

## Connect

Feel free to reach out if you'd like to discuss this project or collaborate!
