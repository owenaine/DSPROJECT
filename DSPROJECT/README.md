# Development of a Machine Learning-Based Sales Prediction System for Small Businesses

## 1. Project Overview

This project develops a machine-learning-based sales prediction system intended to help small businesses use historical transaction data to estimate sales amounts and support business decision-making.

The project has two main parts:

1. **Data analysis and model development** in Jupyter Notebook.
2. **An interactive web dashboard** built with Streamlit, which loads the saved machine learning model and historical sales data.

The dashboard allows a user to explore historical sales information and enter transaction details to obtain an estimated sales amount.

## 2. Project Objectives

### General Objective
To develop a machine-learning-based system that estimates sales amounts using historical sales data to support decision-making in small businesses.

### Specific Objectives
1. Perform data wrangling and feature engineering on the sales dataset.
2. Train and evaluate machine-learning regression algorithms.
3. Identify the best-performing model using evaluation metrics.
4. Integrate the selected model into an interactive dashboard.

## 3. Project Structure

The supplied project folder is organised as follows:

```text
DSPROJECT/
│
├── data/
│   ├── sales_dataset(RAW).csv
│   └── sales_cleaned_data(CLEAN).csv
│
├── JUPYTER_CODE.ipynb
│
├── PRESENTATION_SLIDES.pptx
│
├── Sales_Prediction_System/
│   ├── app.py
│   ├── best_sales_prediction_model.joblib
│   ├── requirements.txt
│   ├── sales_data.csv
│   └── sales_model_metrics.csv
│
└── visualizations/
    ├── actual_vs_predicted_sales.png
    ├── learning_curve_Decision_Tree.png
    ├── learning_curve_Extra_Trees.png
    ├── learning_curve_Gradient_Boosting.png
    ├── learning_curve_Linear_Regression.png
    ├── learning_curve_Random_Forest.png
    ├── model_comparison_MAE.png
    ├── model_comparison_R2.png
    └── model_comparison_RMSE.png
```

## 4. Dataset Description

The project dataset contains **1,000 transaction records**.

- The raw dataset contains **14 columns**.
- The cleaned dataset contains **20 columns**, including six date-related features created during feature engineering.

The original fields include product ID, sale date, sales representative, region, sales amount, quantity sold, product category, unit cost, unit price, customer type, discount, payment method, sales channel, and a combined region/sales representative field.

### Target Variable

`Sales_Amount` is the target variable. It is the value the regression models are trained to estimate.

### Data Preparation

The notebook performs the following preparation tasks:

- Loads and inspects the dataset.
- Checks dataset dimensions, data types, summary statistics, missing values, and duplicate records.
- Removes duplicate records.
- Trims unnecessary spaces from categorical values.
- Converts relevant fields to numeric data types.
- Converts the sale date to a date format.
- Removes records with missing target values or sale dates.
- Filters out invalid records, including non-positive quantities and negative sales or cost/price values.
- Creates date-based features.

### Engineered Features

The notebook derives these six features from `Sale_Date`:

| Feature | Description |
|---|---|
| `Sale_Year` | Calendar year of the transaction |
| `Sale_Month` | Month of the transaction |
| `Sale_Day` | Day of the month |
| `Sale_DayOfWeek` | Day of the week represented numerically |
| `Sale_Quarter` | Calendar quarter |
| `Is_Weekend` | Indicates whether the transaction date falls on a weekend |

## 5. Exploratory Data Analysis

The notebook uses visualisations to examine sales patterns and the relationships between variables. These include:

- Sales amount distribution histogram.
- Total sales by region.
- Sales by product category.
- Quantity sold against sales amount scatter plot.
- Monthly sales trend.
- Sales by sales channel.
- Numerical correlation heatmap.
- Sales amount boxplot for outlier inspection.

These visualisations help describe the dataset before model training and highlight patterns that may be useful for understanding sales.

## 6. Machine Learning Methodology

### Target and Input Features

The target is `Sales_Amount`. The notebook excludes `Sale_Date` and `Region_and_Sales_Rep` from the model inputs, while using the engineered date features.

### Training and Testing

The records are sorted chronologically by sale date. The first 80% are used for training and the final 20% are used for testing. This preserves the time order when evaluating the models.

### Preprocessing Pipeline

A preprocessing pipeline is applied before each regression algorithm:

- **Numerical features:** missing values are filled using the median, then values are standardised using `StandardScaler`.
- **Categorical features:** missing values are filled using the most frequent value, then categories are converted into numerical indicators using `OneHotEncoder`. Unknown categories are ignored during transformation.

### Regression Models

Five regression algorithms are trained and evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Extra Trees Regressor
5. Gradient Boosting Regressor

Each model is combined with the preprocessing pipeline so that the same preparation process is applied consistently.

## 7. Model Evaluation and Results

The models are evaluated using three regression metrics:

- **MAE (Mean Absolute Error):** the average absolute difference between actual and predicted sales. Lower values are better.
- **RMSE (Root Mean Squared Error):** the square root of the average squared prediction error. It penalises larger errors more strongly. Lower values are better.
- **R² (Coefficient of Determination):** indicates how well the model explains variation in the target. A value closer to 1 is generally better. A negative value indicates performance worse than predicting the test-set mean under the usual definition.

### Recorded Model Results

The following values are taken from the supplied `sales_model_metrics.csv` file.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 2547.60 | 2956.59 | -0.0736 |
| Gradient Boosting | 2580.03 | 2986.24 | -0.0953 |
| Random Forest | 2616.48 | 2998.55 | -0.1043 |
| Extra Trees | 2652.26 | 3079.31 | -0.1646 |
| Decision Tree | 2778.36 | 3397.40 | -0.4176 |

**Selected model in the supplied notebook:** Linear Regression. It has the lowest recorded MAE and RMSE among the five models and the highest (least negative) R² of the five. However, all five R² values are negative. The results therefore indicate that the model's predictive performance on the test data is limited and should be improved and validated further before being relied on for real business decisions.

The selected fitted pipeline is saved as `best_sales_prediction_model.joblib`.

## 8. Streamlit Dashboard

The dashboard application is implemented in `Sales_Prediction_System/app.py`. It loads the saved model and the `sales_data.csv` dataset.

The application provides these main sections:

- **Dashboard Home:** displays an overview of historical sales and summary information.
- **Sales Prediction:** accepts transaction details and returns a predicted sales amount.
- **Sales Analytics:** allows users to filter historical transactions by region and product category and explore sales summaries and charts.
- **Model Performance:** displays model evaluation information when the metrics file is available.
- **Model Information:** provides information about the model used by the application.

### Prediction Output

When a user submits transaction details, the dashboard displays:

- **Predicted Sales Amount:** the model's estimated sales amount for the entered transaction.
- **Estimated Product Cost:** quantity sold multiplied by unit cost.
- **Estimated Difference:** predicted sales amount minus estimated product cost.

The estimated difference is a simple calculation, not audited profit. It does not necessarily include other business expenses, taxes, or operating costs.

## 9. Installation and Setup

### Requirements

- Python 3
- Jupyter Notebook (for running the analysis notebook)
- The Python packages listed in `Sales_Prediction_System/requirements.txt`

### Install the packages

Open a terminal or Command Prompt, change directory into `Sales_Prediction_System`, and run:

```bash
python -m pip install -r requirements.txt
```

### Run the dashboard

Make sure these three files are in the same `Sales_Prediction_System` folder:

- `app.py`
- `best_sales_prediction_model.joblib`
- `sales_data.csv`

The `sales_model_metrics.csv` file should also remain in that folder for the model-performance section.

Run the application using:

```bash
python -m streamlit run app.py
```

Streamlit will display a local address in the terminal. Open that address in a web browser to use the dashboard.

### Run the notebook

Open `JUPYTER_CODE.ipynb` in Jupyter Notebook or a compatible notebook environment. Ensure the required dataset is available at the file path expected by the notebook before running its cells.

## 10. Technologies and Libraries

- **Python:** main programming language.
- **Jupyter Notebook:** data wrangling, exploratory analysis, model training, and evaluation.
- **Pandas and NumPy:** data handling and numerical operations.
- **Matplotlib and Seaborn:** data visualisation.
- **Scikit-learn:** preprocessing, regression models, pipelines, and evaluation metrics.
- **Joblib:** saving and loading the trained model.
- **Streamlit:** interactive dashboard development.

## 11. Limitations and Future Improvements

The recorded test results show negative R² values for all five models. This means the current models do not explain the test-set variation well. The system is therefore a project prototype and should not be treated as a guaranteed sales forecasting solution.

Possible improvements include:

- Collecting more representative and reliable historical sales records.
- Investigating data quality and the relationship between input variables and sales amount.
- Reviewing feature selection and feature engineering.
- Tuning model parameters and testing additional regression approaches.
- Using time-aware validation and evaluating performance on newer, unseen transactions.
- Monitoring prediction errors as new sales data becomes available.

## 12. Conclusion

The project demonstrates a complete workflow for a small-business sales prediction prototype: data inspection and cleaning, feature engineering, exploratory data analysis, regression model training, model comparison, model saving, and integration into a Streamlit dashboard. The dashboard makes it possible to explore historical sales and generate estimated sales amounts from entered transaction details. Further model improvement and validation are required before operational use.

---

**Project title:** Development of a Machine Learning-Based Sales Prediction System for Small Businesses  
**Main notebook:** `JUPYTER_CODE.ipynb`  
**Dashboard entry point:** `Sales_Prediction_System/app.py`
