# DATA PREPROCESSING AND FEATURE ENGINEERING
# Dataset: Titanic

# 1. Import Libraries

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Create output folders
os.makedirs("output", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# 2. Load Dataset

df = pd.read_csv("dataset/Titanic-Dataset.csv")

print("\n--- Dataset Exploration ---")
print(df.head())
print("\nShape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())
print("\nStatistics:\n", df.describe())

# Visualize Missing Values

sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Before Preprocessing")
plt.savefig("visualizations/missing_before.png")
plt.show()

# 3. Handle Missing Values

df = df.drop_duplicates()

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Remove Cabin due to excessive missing values
df = df.drop(columns=["Cabin"], errors="ignore")

print("\nMissing Values After Imputation:\n", df.isnull().sum())

sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values After Preprocessing")
plt.savefig("visualizations/missing_after.png")
plt.show()

# 4. Categorical Encoding

df["Sex"] = df["Sex"].map({"female": 0, "male": 1})

df = pd.get_dummies(df, columns=["Embarked"], dtype=int)

df.drop(columns=["PassengerId", "Name", "Ticket"],
        errors="ignore", inplace=True)

print("\nEncoded Dataset:\n", df.head())

# 5. Outlier Detection Using IQR

cols = ["Age", "Fare"]

# Boxplots Before Removal

df[cols].plot(kind="box", subplots=True, layout=(1, 2),
              figsize=(10, 4), title="Before Outlier Removal")

plt.tight_layout()
plt.savefig("visualizations/boxplot_before.png")
plt.show()

# Detect and Remove Outliers

for col in cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    print(f"{col} outliers:", ((df[col] < lower) | (df[col] > upper)).sum())

    df = df[df[col].between(lower, upper)]

# Boxplots After Removal

df[cols].plot(kind="box", subplots=True, layout=(1, 2),
              figsize=(10, 4), title="After Outlier Removal")

plt.tight_layout()
plt.savefig("visualizations/boxplot_after.png")
plt.show()

# 6. Feature Scaling

scale_cols = ["Age", "Fare", "SibSp", "Parch"]

standardized = df.copy()
normalized = df.copy()

standardized[scale_cols] = StandardScaler().fit_transform(df[scale_cols])
normalized[scale_cols] = MinMaxScaler().fit_transform(df[scale_cols])

# Save Scaling Visualizations

standardized[["Age", "Fare"]].hist(figsize=(8, 4))
plt.suptitle("Standardized Features")
plt.tight_layout()
plt.savefig("visualizations/standardization.png")
plt.show()

normalized[["Age", "Fare"]].hist(figsize=(8, 4))
plt.suptitle("Normalized Features")
plt.tight_layout()
plt.savefig("visualizations/normalization.png")
plt.show()

# 7. Save Final Datasets

df.to_csv("output/cleaned_dataset.csv", index=False)
standardized.to_csv("output/standardized_dataset.csv", index=False)
normalized.to_csv("output/normalized_dataset.csv", index=False)

# 8. Final Summary

print("\n--- Final Results ---")
print("Original Shape:", pd.read_csv("dataset/Titanic-Dataset.csv").shape)
print("Cleaned Shape:", df.shape)
print("Remaining Missing Values:", df.isnull().sum().sum())
print("Remaining Duplicates:", df.duplicated().sum())

print("\nAll preprocessing steps completed successfully!")