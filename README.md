# Student Exam Score Prediction System 🎓📊

An end-to-end Machine Learning regression pipeline developed to predict student exam performance based on academic, behavioral, and demographic features. This project serves as an early-warning intervention tool for educational institutions to identify at-risk students and provide timely academic support.

---

## 📌 Project Overview

Educational institutions often face challenges in identifying students who need extra academic assistance before final assessments take place. This project implements a supervised machine learning solution that uses historical academic records and behavioral patterns to forecast student exam marks (`exam_score`).

### Key Objectives
* Predict student numerical exam scores accurately using regression techniques.
* Identify key behavioral factors (e.g., study hours, attendance) driving student outcomes.
* Establish an analytical baseline for proactive academic intervention.

---

## 🗂️ Dataset Description

The project utilizes a dataset containing **10,000 student records** across 8 distinct features:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `study_hours` | Numerical | Number of daily/weekly dedicated study hours |
| `attendance` | Numerical | Student attendance percentage |
| `sleep_hours` | Numerical | Average daily sleep duration (hours) |
| `internet_usage` | Numerical | Daily recreational internet usage (hours) |
| `assignments_completed` | Numerical | Total number of completed assignments |
| `previous_score` | Numerical | Historical academic performance score |
| `placement_status` | Categorical | Placement readiness status (`Placed` / `Not Placed`) |
| `exam_score` | Numerical | **Target Variable:** Final examination score |

---

## ⚙️ Pipeline & Methodology

1. **Data Ingestion & Cleaning:**
   * Validated data integrity (0 missing values across all 10,000 entries).
2. **Preprocessing:**
   * Categorical feature transformation via `LabelEncoder` (`placement_status` $\rightarrow$ binary encoded).
   * Feature-target separation and 80/20 train-test split (`random_state=42`).
3. **Exploratory Data Analysis (EDA):**
   * Correlation analysis: Identified strong positive correlation between `study_hours` and `exam_score` ($r \approx 0.563$) and moderate positive correlation with `attendance` ($r \approx 0.223$).
   * Distribution and scatter visualizations with `Seaborn` and `Matplotlib`.
4. **Model Training & Evaluation:**
   * Trained and benchmarked three distinct regression algorithms:
     * **Linear Regression** (Baseline model)
     * **Decision Tree Regressor**
     * **Random Forest Regressor** (Ensemble technique)

---

## 📈 Model Performance & Evaluation

Models were evaluated on unseen test data (2,000 samples) across Mean Absolute Error (**MAE**), Mean Squared Error (**MSE**), and Coefficient of Determination (**R² Score**):

| Model | MAE | MSE | R² Score | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest Regressor** | **4.8227** | 42.5317 | 0.8149 | **Best Overall:** Lowest average error ($\approx 4.8$ marks) |
| **Linear Regression** | 5.1487 | **41.7670** | **0.8182** | **Strong Baseline:** Explains ~81.8% of score variance |
| **Decision Tree Regressor** | 6.2799 | 81.8257 | 0.6438 | **Underperformed:** High variance without ensemble regularization |

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.x
* **Core Libraries:**
  * Data Manipulation: `pandas`, `numpy`
  * Data Visualization: `matplotlib`, `seaborn`
  * Machine Learning: `scikit-learn`
* **Environment:** Jupyter Notebook / Google Colab

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/Raghavendra-yt/SQrock_Task_2.git](https://github.com/Raghavendra-yt/SQrock_Task_2.git)
cd SQrock_Task_2
