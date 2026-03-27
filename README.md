# Social Media User Engagement Analysis using Random Forest

## 📋 Project Description

This project focuses on predicting **User Engagement Score** on social media using ensemble machine learning models. The main emphasis is on **Random Forest Regressor**, with additional experiments using single Decision Trees and Multiple Linear Regression.

The notebook demonstrates efficient techniques for handling large datasets, including custom categorical encoding, data sampling, and proper train/validation splitting to avoid data leakage.

## 🛠️ Technologies & Libraries

- **pandas** & **numpy**
- **scikit-learn** (RandomForestRegressor, LinearRegression, metrics)
- **seaborn** & **matplotlib**
- Custom helper functions for data processing

## 📁 Files

- `cont_jermy.ipynb` → Continuation Jupyter Notebook (optimized version)
- https://www.kaggle.com/datasets/rockyt07/social-media-user-analysis → Original dataset
  
## 🚀 How to Run
Install dependencies:Bashpip install pandas numpy scikit-learn seaborn matplotlib
Open the notebook:Bashjupyter notebook cont_jermy.ipynb

📊 Key Techniques & Steps

Fast categorical encoding using train_cats()
Custom proc_df() function for processing and splitting features/target
Optimized data handling with .feather format for speed
Proper train/validation split to prevent data leakage
Feature importance analysis
Ensemble predictions visualization (how Random Forest improves with more trees)
Single tree visualization with plot_tree
Comparison with Multiple Linear Regression

🔍 Main Models

Random Forest Regressor (with n_estimators=100, max_samples=20000, min_samples_leaf=3, OOB score)
Single Decision Tree (with and without depth limit)
Multiple Linear Regression (with scaling)

📈 Key Results Highlights

Random Forest achieved strong performance (~0.95 R² on validation)
Clear improvement in R² as the number of trees increases
Feature importance ranking was extracted
Out-of-Bag (OOB) score used for validation
Demonstrated the effect of bagging and randomness in Random Forest
