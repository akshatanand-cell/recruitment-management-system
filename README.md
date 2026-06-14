# 🎯 Recruitment Management System — Decision Tree Classifier
### FED KIIT Skill Hunt 2026 | Akshat Anand

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)
![Accuracy](https://img.shields.io/badge/Accuracy-69%25-green?style=flat-square)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.784-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-red?style=flat-square)

---

## 📋 Problem Statement

Recruitment teams receive hundreds of applications and need an efficient, data-driven way to shortlist candidates. This project builds a **Decision Tree Classification** system that analyzes 8 candidate features and predicts whether a candidate should be selected for the next recruitment stage.

---

## 🏗️ Project Structure

```
recruitment-management-system/
│
├── 📄 recruitment_model.py       # Main ML pipeline
├── 📄 generate_data.py           # Dataset generation
├── 📄 recruitment_data.csv       # Dataset (500 candidates)
├── 📄 model_predictions.csv      # Test set predictions
│
├── 📊 Visualizations/
│   ├── plot_1_eda.png            # EDA Overview Dashboard
│   ├── plot_2_correlation.png    # Feature Correlation Heatmap
│   ├── plot_3_violin.png         # Score Distribution Violin Plots
│   ├── plot_4_confusion_roc.png  # Confusion Matrix + ROC Curve
│   ├── plot_5_feature_importance.png  # Feature Importance
│   ├── plot_6_tree.png           # Decision Tree Visualization
│   └── plot_7_validation.png     # CV + Depth Analysis
│
└── 📄 README.md
```

---

## 📊 Dataset Features

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Candidate age (21–45) |
| Education Level | Ordinal | 0=High School, 1=Bachelor's, 2=Master's, 3=PhD |
| Years of Experience | Numeric | Total work experience |
| Technical Skill Score | Numeric | Technical assessment score (40–100) |
| Aptitude Test Score | Numeric | Aptitude test result (40–100) |
| Communication Score | Numeric | Communication assessment (40–100) |
| Number of Certifications | Numeric | Professional certifications count |
| Previous Job Experience | Binary | 0=No, 1=Yes |
| **Selected** (Target) | Binary | **0=Not Selected, 1=Selected** |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/akshatanand-cell/recruitment-management-system.git
cd recruitment-management-system
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 3. Generate dataset
```bash
python generate_data.py
```

### 4. Run the full ML pipeline
```bash
python recruitment_model.py
```

---

## 📈 Model Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **69.00%** |
| **ROC-AUC Score** | **0.7838** |
| **CV Accuracy (5-fold)** | **71.80% ± 3.76%** |
| **Precision (Selected)** | 0.76 |
| **Recall (Selected)** | 0.64 |
| **F1-Score** | 0.69 |

### Best Hyperparameters (GridSearchCV)
```python
{
    'criterion': 'gini',
    'max_depth': 6,
    'min_samples_leaf': 4,
    'min_samples_split': 2
}
```

---

## 🎯 Live Prediction Demo

```python
candidate = {
    "Age": 26,
    "Education_Level": 2,        # Master's
    "Years_of_Experience": 3,
    "Technical_Skill_Score": 88,
    "Aptitude_Test_Score": 85,
    "Communication_Score": 82,
    "Number_of_Certifications": 4,
    "Previous_Job_Experience": 1
}
# Result: ✅ SELECTED | Confidence: 100%
```

---

## 🔑 Key Insights

1. **Technical Skill Score** is the most important predictor of selection
2. **Education Level** is the second strongest feature
3. **Certifications** significantly boost selection probability
4. **Previous Job Experience** provides strong signal
5. Candidates with Technical Score > 80 AND Education ≥ Master's have ~85% selection rate

---

## 📉 Visualizations Generated

- **EDA Dashboard** — Distribution of all features by selection status
- **Correlation Heatmap** — Feature relationships
- **Violin Plots** — Score distributions (Selected vs Not Selected)
- **Confusion Matrix** — Model prediction accuracy
- **ROC Curve** — AUC = 0.784
- **Feature Importance** — Top predictive factors
- **Decision Tree** — Visual tree structure (3 levels)
- **Depth Analysis** — Overfitting check

---

## 🛠️ Technologies Used

- **Python 3.8+**
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **Scikit-learn** — ML model, GridSearchCV, metrics
- **Matplotlib** — Visualizations
- **Seaborn** — Statistical plots

---

## 👤 Author

**Akshat Anand**
FED KIIT Skill Hunt 2026
Session by Mr. Mayank Sultania

---

*Built with 🧡 for FED KIIT*
