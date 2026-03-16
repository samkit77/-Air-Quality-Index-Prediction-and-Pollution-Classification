# Air Quality Index Prediction and Pollution Classification using Machine Learning

This project implements a machine learning system for **predicting Air Quality Index (AQI)** and **classifying pollution levels** using environmental pollutant data.

The system performs both **regression and classification tasks**:

- **Regression** is used to predict the numerical AQI value.
- **Classification** is used to categorize pollution levels based on pollutant indicators.

The project demonstrates a complete **machine learning workflow**, including data preprocessing, feature engineering, model training, evaluation, and comparison across multiple algorithms.

---

# Project Overview

Air pollution is a major environmental and public health challenge.  
This project analyzes environmental pollutant indicators such as **SO₂, NO₂, and SPM** to estimate the **Air Quality Index (AQI)** and determine pollution severity.

The system applies machine learning techniques to understand relationships between pollutants and overall air quality.

The project includes:

- Data preprocessing and cleaning
- Feature engineering based on AQI environmental standards
- Training and evaluating multiple machine learning models
- Predicting AQI values and pollution categories

---

# Dataset

The dataset contains environmental monitoring data including pollutant measurements collected across different locations.

Key pollutant indicators used in the project:

- **SO₂ (Sulfur Dioxide)**
- **NO₂ (Nitrogen Dioxide)**
- **SPM (Suspended Particulate Matter)**

These pollutants are used to compute **AQI sub-indices**, which are then used to calculate the overall **Air Quality Index (AQI)**.

---

# Feature Engineering

To estimate air quality, pollutant values are transformed into AQI sub-indices:

- **SOi** – SO₂ sub-index
- **Noi** – NO₂ sub-index
- **SPMi** – SPM sub-index

The overall AQI value is calculated using the maximum of the pollutant sub-indices.

These engineered features are then used as input for machine learning models.

---

# Machine Learning Approach

The project explores both **regression and classification approaches**.

### Regression Task

Regression models are used to predict the **numerical AQI value**.

Models evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Classification Task

Classification models are used to predict the **pollution category based on AQI indicators**.

Models evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

Random Forest models were selected as the **best performing models** for both regression and classification tasks.

---

# Model Evaluation

Different evaluation metrics were used to analyze model performance.

### Regression Metrics

- Root Mean Squared Error (RMSE)
- R² Score

### Classification Metrics

- Accuracy
- Confusion Matrix
- Cohen's Kappa Score

These metrics allow comparison between different machine learning models.

---



# Training the Models

To train the models, run the training pipeline:

```bash
python src/train.py
```

This script will:

1. Load and preprocess the dataset  
2. Perform feature engineering  
3. Train multiple machine learning models  
4. Evaluate model performance  
5. Save the trained models

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Jupyter Notebook

---

<img width="500" height="350" src="output/prediction_1.png">
<img width="500" height="350" src="output/prediction_2.png">
