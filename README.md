# Breast Cancer Prediction System

An end-to-end Machine Learning project that uses **Logistic Regression** to classify breast tumour measurements as Benign (B) or Malignant (M).

The project includes data preprocessing, model training, evaluation, an interactive Streamlit application, and CSV-based batch prediction.

## Project Overview

Breast cancer datasets contain measurements of cell nuclei that can be used to study patterns associated with benign and malignant tumours.

This project applies machine learning techniques to the Breast Cancer Wisconsin dataset to build an educational classification system.

## Objectives

- Analyse and preprocess breast cancer data.
- Train a Logistic Regression classification model.
- Evaluate model performance using standard classification metrics.
- Build an interactive web application using Streamlit.
- Support individual and CSV batch predictions.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Workflow

1. Load the dataset.
2. Perform data cleaning.
3. Separate independent features and target variable.
4. Split the dataset into training and testing sets.
5. Apply StandardScaler using a Scikit-learn Pipeline.
6. Train the Logistic Regression model.
7. Evaluate model performance.
8. Save the trained model.
9. Build the Streamlit application.
10. Generate individual and batch predictions.

## Dataset Information

- Dataset: Breast Cancer Wisconsin Diagnostic Dataset
- Total records: 569
- Original columns: 33
- Input features: 30
- Target variable: `diagnosis`
- Benign class: B
- Malignant class: M

Dataset source: [YBI Foundation Cancer Dataset](https://github.com/YBIFoundation/Dataset/raw/main/Cancer.csv)

## Model Performance

The model was evaluated using a 70:30 training-testing split.

| Metric | Result |
|---|---:|
| Accuracy | 97.08% |
| ROC-AUC Score | 0.9975 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Benign (B) | 0.96 | 0.99 | 0.98 |
| Malignant (M) | 0.98 | 0.94 | 0.96 |

## Application Features

- Interactive tumour measurement input form.
- Individual prediction using the trained model.
- Benign and malignant class probability outputs.
- CSV file upload for batch predictions.
- Prediction summary for uploaded records.
- Downloadable prediction results.

## Project Structure

```text
Breast-Cancer-Prediction/
│
├── app.py
├── train_model.py
├── check_data.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── data/
│   └── Cancer.csv
│
├── models/
│   └── cancer_model.pkl
│
└── outputs/
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── diagnosis_distribution.png
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Breast-Cancer-Prediction.git
```

### 2. Open the project folder

```bash
cd Breast-Cancer-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

### 7. Retrain the model (optional)

```bash
python train_model.py
```

## Evaluation Visualizations

The `outputs/` directory contains:

- Confusion Matrix
- ROC Curve
- Diagnosis Distribution

## Future Improvements

- Improve model evaluation and validation.
- Compare Logistic Regression with other classification algorithms.
- Add more detailed data visualizations.
- Improve the user interface.
- Deploy the application online.

## Disclaimer

This project is developed for educational and academic purposes only. It is not clinically validated and must not be used as a medical diagnostic tool or to guide treatment decisions. Medical decisions should be made with qualified healthcare professionals.

## Author

**Shrushti Shewale**

GitHub: [Shrushti8855](https://github.com/Shrushti8855)

LinkedIn: [Shrushti Shewale](https://www.linkedin.com/in/shrushti-shewale-254004278/)
