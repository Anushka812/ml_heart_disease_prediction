Heart Disease Prediction Using Machine Learning
A comparative machine learning study for predicting the presence of heart disease using clinical parameters from the Cleveland Heart Disease dataset.

📋 Overview
This project applies several supervised classification algorithms to predict whether a patient has heart disease based on 13 medical attributes. The goal is to build and evaluate models that can serve as a screening aid, helping to identify high-risk individuals using readily available clinical data.

The implementation emphasizes:

Systematic comparison of logistic regression, K-nearest neighbours, support vector machines, and tree-based models

Managing a small, real-world medical dataset

Proper handling of categorical features and scaling

Evaluation beyond simple accuracy (sensitivity, specificity, ROC-AUC)

🗂️ Dataset
The Cleveland Heart Disease dataset (UCI Machine Learning Repository) is used, containing 303 patient records and 14 attributes (including the target).

Feature Description
age – Age in years (numerical)

sex – Gender (1 = male, 0 = female) (categorical)

cp – Chest pain type (0-3) (categorical)

trestbps – Resting blood pressure in mm Hg (numerical)

chol – Serum cholesterol in mg/dl (numerical)

fbs – Fasting blood sugar > 120 mg/dl (1 = true, 0 = false) (categorical)

restecg – Resting electrocardiographic results (0-2) (categorical)

thalach – Maximum heart rate achieved (numerical)

exang – Exercise induced angina (1 = yes, 0 = no) (categorical)

oldpeak – ST depression induced by exercise relative to rest (numerical)

slope – Slope of the peak exercise ST segment (0-2) (categorical)

ca – Number of major vessels coloured by fluoroscopy (0-3) (ordinal categorical)

thal – Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect) (categorical)

Target Variable

target: 0 = no heart disease, 1 = heart disease present
(original multiple severity classes are condensed into binary)

Dataset Challenges

Small sample size: Only 303 records, making overfitting a real risk.

Class imbalance: Slightly more positive (disease) cases than negative, requiring attention to metrics like sensitivity and specificity.

Categorical encoding: Several features are ordinal or nominal and need appropriate preprocessing.

🧠 Machine Learning Approach

Algorithms Compared

Logistic Regression – Linear, probabilistic; serves as a well-calibrated baseline model.

K-Nearest Neighbours (KNN) – Instance-based, distance-driven; requires feature scaling.

Support Vector Machine (SVM) – Maximises margin; effective on small datasets with the right kernel.

Decision Tree – Highly interpretable, tree-structured medical rules.

Random Forest – Ensemble (bagging) that reduces overfitting and provides feature importance.

Gradient Boosting (XGBoost) – Ensemble (boosting) that often delivers top performance on tabular data.

Preprocessing Pipeline

Handling missing values – Imputation for any placeholder ? values (e.g., in ca or thal).

One-hot encoding – For nominal categorical features like cp, restecg, slope, thal.

Standardization (Z-score) – For distance-based and regularized models (KNN, SVM, Logistic Regression) to bring all numerical features to a comparable scale.

Train-test split – 80/20 stratified split to preserve class proportion.

Evaluation Strategy

Given the medical context, the focus is on multiple metrics:

Accuracy – Overall correctness

Precision – When disease is predicted, how often is it correct?

Recall (Sensitivity) – What proportion of actual patients are caught?

Specificity – How well are healthy patients identified?

F1-score – Harmonic mean of precision and recall

ROC-AUC score – Overall ability to discriminate between classes

Confusion matrix – For detailed per-class error analysis

Additionally, 10-fold cross-validation is applied on the training set to tune hyperparameters and assess model stability.

Key Findings

Tree-based ensemble methods (Random Forest, XGBoost) consistently outperform simpler models, with XGBoost achieving the highest test accuracy (~90%).

SVM with an RBF kernel is a strong contender, especially after proper scaling, even on this small dataset.

Logistic Regression provides a robust, interpretable baseline where coefficients directly show the influence of each feature.

Feature importance from Random Forest and XGBoost highlights thal, ca, oldpeak, and cp (chest pain type) as the most discriminative attributes, aligning with established medical knowledge.

The XGBoost model missed very few diseased cases (high recall) while keeping a low false-positive rate.

The Decision Tree tended to overfit, showing perfect training scores but lower generalisation.

⚙️ Installation & Usage
Prerequisites
Python 3.7+

pip

Setup
Clone the repository

bash
git clone https://github.com/yourusername/heart-disease-prediction-ml.git
cd heart-disease-prediction-ml
Create and activate a virtual environment (recommended)

bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
Install dependencies

bash
pip install -r requirements.txt
Dependencies
text
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
xgboost>=1.6.0   # optional, for gradient boosting
Execution
Open the Jupyter Notebook and run all cells:

bash
jupyter notebook heart_disease_prediction.ipynb
All visualisations (confusion matrices, ROC curves, feature importance) will be displayed inline.

📈 Visualizations
The notebook generates:

A correlation heatmap of all features against the target

Overlaid ROC curves for all models to compare AUC values

A feature importance plot from tree-based models

Confusion matrices for the best-performing models

💡 Healthcare Context & Limitations
Potential Use
Risk stratification tool in non-specialist settings to flag patients for further cardiological examination.

Educational resource for medical students to understand diagnostic indicators.

Ethical & Practical Limitations
Not a diagnostic device: This is a machine learning exercise using a small historical dataset; it must not be used for real clinical decisions.

Data vintage: The Cleveland data was collected in the 1980s; current risk factors and population characteristics may differ.

Limited sample: 303 records are insufficient to capture rare presentations or comorbidities.

No patient history: Important factors like family history, smoking, and lifestyle are absent.

Bias: The dataset is from a single source and mainly represents a particular demographic; predictions may not generalise globally.

🚀 Future Work
Incorporate missing data handling for real-world robustness

Apply SMOTE or other resampling techniques to balance classes

Explore deep learning models (e.g., MLP) for comparison

Build a simple Streamlit or CLI interface for demonstration

Validate model on an external dataset (e.g., Hungarian or Swiss heart disease sets)

Add model explainability with SHAP values

Dockerise the environment for reproducibility

Author

Anushka Jain

GitHub: Anushka812

LinkedIn: https://linkedin.com/in/anushka-j

📝 License
This project is licensed under the MIT License – see the LICENSE file.

🙏 Acknowledgments
GeeksforGeeks for the project tutorial

UCI Machine Learning Repository for the Cleveland Heart Disease dataset

Creators of scikit-learn and XGBoost

This project is an educational implementation of machine learning concepts in healthcare. It is not intended for actual medical diagnosis.
