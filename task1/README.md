# Data Preprocessing and Feature Engineering

This project applies common data preprocessing and feature engineering techniques to the Titanic dataset. The workflow cleans the raw data, encodes categorical features, removes outliers, scales numerical features, and saves processed datasets for future machine learning tasks.

## Dataset

The source file is `dataset/Titanic-Dataset.csv`.

- Original shape: **891 rows and 12 columns**
- Target column: `Survived`
- The script handles missing values in `Age`, `Fare`, and `Embarked`
- The `Cabin` column is removed because it contains too many missing values

## Preprocessing Workflow

1. Load and explore the Titanic dataset
2. Check data types, missing values, duplicate rows, and summary statistics
3. Remove duplicate records
4. Fill missing `Age` and `Fare` values with their median
5. Fill missing `Embarked` values with the mode
6. Remove the `Cabin` column
7. Encode `Sex` as 0 for female and 1 for male
8. Apply one-hot encoding to `Embarked`
9. Remove `PassengerId`, `Name`, and `Ticket`
10. Detect and remove outliers from `Age` and `Fare` using the IQR method
11. Standardize `Age`, `Fare`, `SibSp`, and `Parch`
12. Normalize `Age`, `Fare`, `SibSp`, and `Parch`
13. Save cleaned and scaled datasets and generate visualizations

## Project Structure

```text
task1/
├── data_preprocessing.py
├── dataset/
│   └── Titanic-Dataset.csv
├── output/
│   ├── cleaned_dataset.csv
│   ├── standardized_dataset.csv
│   └── normalized_dataset.csv
├── visualizations/
│   ├── missing_before.png
│   ├── missing_after.png
│   ├── boxplot_before.png
│   ├── boxplot_after.png
│   ├── standardization.png
│   └── normalization.png
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.8 or later
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Installation

From the project directory, create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the preprocessing script from the project directory:

```bash
python data_preprocessing.py
```

The script prints dataset summaries and preprocessing results in the terminal. It also displays plots and saves them to the `visualizations` directory.

## Generated Output

| File | Description |
|---|---|
| `output/cleaned_dataset.csv` | Dataset after missing-value handling, encoding, and outlier removal |
| `output/standardized_dataset.csv` | Cleaned dataset with standardized numerical features |
| `output/normalized_dataset.csv` | Cleaned dataset with min-max normalized numerical features |

## Technologies Used

- **pandas** and **numpy** for data manipulation
- **matplotlib** and **seaborn** for visualization
- **scikit-learn** for standardization and normalization