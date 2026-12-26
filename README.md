[README.md](https://github.com/user-attachments/files/36868958/README.md)
# Credit Wise: Loan Approval Predictor

A machine learning application that estimates whether a loan application is likely to be approved, based on the applicant's financial and personal profile. The project covers data cleaning, exploratory analysis, feature engineering, model comparison and an interactive Streamlit interface.

## Live Demo

**Streamlit application:** _Link to be added_

<!-- Replace the line above with: **Streamlit application:** [Open Credit Wise](https://your-app-name.streamlit.app) -->

## Table of Contents

- [Features](#features)
- [System Overview](#system-overview)
- [Dataset](#dataset)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Model Performance](#model-performance)
- [Application Workflow](#application-workflow)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

## Features

- **Predictor:** approval decision, approval probability, model confidence, risk tier and a summary of key applicant factors (credit score, debt-to-income ratio, loan-to-income multiple and collateral coverage).
- **Analytics and Model Insights:** approval split, credit score and DTI distributions, approval rate by loan purpose, model comparison, confusion matrix and feature correlations.
- **Data Explorer:** filter the dataset by approval status, loan purpose and credit score, and download the result as CSV.

The risk factor summary is rule-based and is shown alongside the prediction. It does not explain how the model reached its decision.

## System Overview

```mermaid
flowchart LR
    A[("loan_approval_data.csv")] --> B["credit_wise.ipynb<br/>Analysis and model training"]
    B --> C["models/model.pkl<br/>models/scaler.pkl"]
    C --> D["app.py<br/>Streamlit application"]
    A --> D
    E(["User"]) <--> D
```

## Dataset

`loan_approval_data.csv` contains 1,000 records and 20 columns. Each column has 50 missing values.

| Group | Columns |
|---|---|
| Identifier | `Applicant_ID` (dropped before training) |
| Income and assets | `Applicant_Income`, `Coapplicant_Income`, `Savings`, `Collateral_Value` |
| Credit profile | `Credit_Score`, `Existing_Loans`, `DTI_Ratio` |
| Loan details | `Loan_Amount`, `Loan_Term`, `Loan_Purpose` |
| Personal profile | `Age`, `Gender`, `Marital_Status`, `Dependents`, `Education_Level` |
| Employment and location | `Employment_Status`, `Employer_Category`, `Property_Area` |
| Target | `Loan_Approved` (Yes / No) |

After imputation, 298 applications (29.8%) are approved and 702 (70.2%) are not. In the exploratory analysis, `Credit_Score` (correlation 0.45) and `DTI_Ratio` (correlation -0.44) have the strongest linear relationships with approval.

## Machine Learning Pipeline

```mermaid
flowchart TD
    A["Load raw data<br/>1,000 rows, 20 columns"] --> B["Impute missing values<br/>Numeric: mean<br/>Categorical: most frequent"]
    B --> C["Exploratory data analysis"]
    C --> D["Drop Applicant_ID"]
    D --> E["Encode categories<br/>Label: Education_Level, Loan_Approved<br/>One-hot: six other columns"]
    E --> F["Feature engineering<br/>Replace DTI_Ratio and Credit_Score<br/>with their squares"]
    F --> G["Train-test split<br/>80 / 20, random_state = 42"]
    G --> H["Standard scaling<br/>Fitted on training data only"]
    H --> I["Logistic Regression"]
    H --> J["K-Nearest Neighbors, k = 5"]
    H --> K["Gaussian Naive Bayes"]
    I --> L["Evaluate and compare"]
    J --> L
    K --> L
```

The final feature matrix has 27 columns.

## Model Performance

Results on the 200-record test set, using the engineered features:

| Model | Precision | Recall | F1 Score | Accuracy |
|---|---|---|---|---|
| **Logistic Regression** | **0.790** | **0.803** | **0.797** | **0.875** |
| Gaussian Naive Bayes | 0.783 | 0.770 | 0.777 | 0.865 |
| K-Nearest Neighbors (k = 5) | 0.620 | 0.508 | 0.559 | 0.755 |

Precision is the primary selection metric, since approving an unsuitable applicant is treated as the costlier error. Logistic Regression ranks first on all four metrics.

Confusion matrix for Logistic Regression:

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 126 | 13 |
| **Actual: Yes** | 12 | 49 |

## Application Workflow

```mermaid
flowchart TD
    A["User enters applicant details"] --> B["Submit form"]
    B --> C["Build the 27-feature vector"]
    C --> D["Apply the saved scaler"]
    D --> E["Saved model predicts class and probability"]
    E --> F{"Predicted class"}
    F -->|"1"| G["Loan Approved"]
    F -->|"0"| H["Loan Not Approved"]
    G --> I["Show probability, confidence,<br/>risk tier and applicant factors"]
    H --> I
```

Risk tiers are based on the approval probability:

| Approval probability | Risk tier |
|---|---|
| 70% or higher | Low Risk |
| 40% to below 70% | Moderate Risk |
| Below 40% | High Risk |

## Project Structure

```
.
├── app.py                    # Streamlit application
├── credit_wise.ipynb         # Data analysis and model training
├── loan_approval_data.csv    # Dataset
├── requirements.txt          # Application dependencies
├── models/
│   ├── model.pkl             # Trained classifier
│   └── scaler.pkl            # Fitted StandardScaler
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- pip

### Installation

```bash
git clone <repository-url>
cd <repository-folder>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

To run the notebook, install its additional dependencies:

```bash
pip install jupyter matplotlib seaborn
```

### Model Files

The application requires `models/model.pkl` and `models/scaler.pkl`. If they are not present, run all cells in `credit_wise.ipynb`, then run the following in a new cell:

```python
import pickle
from pathlib import Path

Path("models").mkdir(exist_ok=True)

with open("models/model.pkl", "wb") as f:
    pickle.dump(log_model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
```

Load pickle files only from sources you trust, and use the same scikit-learn version to save and load them.

### Run the Application

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501` by default.

## Limitations

- This project is for educational and demonstration purposes. It must not be used for real lending decisions.
- The dataset is small (1,000 records), and results come from a single train-test split without cross-validation.
- Missing values are imputed before the split, so some test set information influences training data.
- The 50 missing target labels are filled with the most frequent class (`No`). Removing those rows would be more reliable.
- `Gender` and `Marital_Status` are used as model inputs. A real credit system would require a fairness review and compliance with applicable lending regulations.
- Predictions for values outside the training data range are extrapolations and may be unreliable.

## Acknowledgements

The Streamlit interface was developed with some assistance from AI tools.
