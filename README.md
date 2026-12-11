# Cab Booking Demand Prediction

A machine learning project analysing cab booking patterns and predicting total bookings using historical demand, time, and weather-related features.

**Tools:** Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Jupyter Notebook

## Project Overview

This project explores the relationship between different variables in a cab booking system and the total number of bookings.

The analysis examines temporal, seasonal, and weather-related features to understand their relationship with booking demand. Multiple regression models are then trained and evaluated to compare their ability to predict total bookings.

## Analytical Workflow

### 1. Data Preparation

- Loaded the training and testing datasets and their corresponding booking labels.
- Combined the training features with the target variable, `Total_Booking`.
- Extracted hour, month, and weekday information from the datetime field.
- Converted selected variables into categorical data types.
- Applied label encoding to categorical features.
- Examined missing values and prepared the data for modelling.

### 2. Exploratory Data Analysis

Explored relationships between booking demand and the available features, including:

- Hour of the day and month.
- Weekday and season.
- Holidays and working days.
- Weather conditions.
- Temperature and perceived temperature.
- Humidity and wind speed.

Visualisations include histograms, column charts, scatter plots, correlation heatmaps, pair plots, box plots, and violin plots.

### 3. Feature Processing

The notebook applies:
- Label encoding for categorical variables.
- Outlier removal.
- Feature selection techniques.
- Feature transformations.

### 4. Regression Modelling

Eight regression approaches are implemented and compared:

| Model | Approach |
|---|---|
| Lasso Regression | Regularised linear regression |
| Linear Regression | Linear regression |
| Decision Tree | Tree-based regression |
| Support Vector Regression | Support vector regression |
| SVR with GridSearchCV | Hyperparameter tuning |
| Random Forest | Ensemble regression |
| Random Forest with GridSearchCV | Hyperparameter tuning |
| AdaBoost | Boosting-based regression |

### 5. Model Evaluation

Model performance is evaluated using **Root Mean Squared Error (RMSE)**, comparing predicted booking counts against the test-set values.

The notebook also visualises predicted and actual values to examine model performance.

## Model Comparison

The recorded RMSE results are:

| Model | RMSE |
|---|---:|
| Linear Regression | 164.39 |
| Lasso Regression | 164.51 |
| SVR with GridSearchCV | 169.50 |
| Support Vector Regression | 170.96 |
| Random Forest with GridSearchCV | 209.76 |
| Random Forest | 210.77 |
| AdaBoost | 206.51 |
| Decision Tree | 224.23 |

Linear Regression achieved the lowest RMSE among the eight evaluated approaches in this notebook.

## Technologies

| Technology | Application |
|---|---|
| Python | Data analysis and modelling |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and regression models |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Jupyter Notebook | Analysis environment |

## Repository Contents

| File | Description |
|---|---|
| `Cab_Booking_System.ipynb` | Notebook containing data preparation, exploratory analysis, regression modelling, and evaluation |
| `Cab Booking System.md` | Project document |
| `output_*.png` | Generated analysis and visualisation outputs |

## Running the Project

1. Clone the repository:

```bash
git clone https://github.com/devroopb/Cab_Booking_System.git
```

2. Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

3. Place the required dataset files in a `Dataset` directory in the project working directory:
   - `train.csv`
   - `train_label.csv`
   - `test.csv`
   - `test_label.csv`

4. Open `Cab_Booking_System.ipynb` in Jupyter Notebook or Google Colab.

5. Run the notebook cells sequentially.

---

**Author:** Devroop Banerjee

**Repository:** [Cab Booking System](https://github.com/devroopb/Cab_Booking_System)
