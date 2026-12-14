
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df = pd.read_csv("student_performance.csv")

print("\n===== STUDENT PERFORMANCE DATA =====")
print(df)

# 2. Dataset Information
print("\n===== DATASET INFORMATION =====")
print(df.info())

# 3. Statistical Summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# 4. Check Missing Values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 5. Average Marks
df["Average"] = df[["Math", "Science", "English"]].mean(axis=1)

print("\n===== STUDENT AVERAGE MARKS =====")
print(df[["Student", "Average"]])

# 6. Highest and Lowest Average
print("\n===== HIGHEST PERFORMER =====")
print(df.loc[df["Average"].idxmax()])

print("\n===== LOWEST PERFORMER =====")
print(df.loc[df["Average"].idxmin()])

# 7. Correlation Analysis
print("\n===== CORRELATION =====")
print(df[["Math", "Science", "English", "Attendance"]].corr())

# 8. Bar Chart
plt.figure(figsize=(10, 5))
sns.barplot(data=df, x="Student", y="Average")
plt.title("Student Average Performance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("student_performance.png")
plt.show()

# 9. Correlation Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(
    df[["Math", "Science", "English", "Attendance"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Subject Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nEDA Analysis Completed Successfully!")


# STEP 5: Trends, Patterns and Anomalies

print("\n===== TRENDS AND PATTERNS =====")

# Subject-wise average
print("\nSubject-wise Average:")
print(df[["Math", "Science", "English"]].mean())

# Attendance Analysis
print("\nAttendance Statistics:")
print(df["Attendance"].describe())

# Students with attendance below 80
print("\nLow Attendance Students:")
print(df[df["Attendance"] < 80][["Student", "Attendance"]])

# Missing Data Analysis
print("\nMissing Data:")
print(df[df.isnull().any(axis=1)])

print("\n===== INSIGHTS =====")
print("Highest Average:", df["Average"].max())
print("Lowest Average:", df["Average"].min())
print("Overall Average:", df["Average"].mean())


# STEP 6: Data Cleaning

print("\n===== DATA CLEANING =====")

# Check missing values
print("\nBefore Cleaning:")
print(df.isnull().sum())

# Fill missing Science marks with average Science marks
df["Science"] = df["Science"].fillna(
    df["Science"].mean()
)

# Check missing values after cleaning
print("\nAfter Cleaning:")
print(df.isnull().sum())

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df)

print("\nData Cleaning Completed Successfully!")

# Recalculate averages after data cleaning
df["Average"] = df[["Math", "Science", "English"]].mean(axis=1)

print("\n===== UPDATED AVERAGES =====")
print(df[["Student", "Average"]])


# STEP 7: Hypothesis Testing

from scipy.stats import pearsonr

# Calculate correlation between attendance and average marks
correlation, p_value = pearsonr(
    df["Attendance"],
    df["Average"]
)

print("\n===== HYPOTHESIS TESTING =====")

print("H0: Attendance has no linear correlation with performance.")
print("H1: Attendance has a linear correlation with performance.")

print("\nCorrelation:", correlation)
print("P-value:", p_value)

if p_value < 0.05:
    print("Result: Reject H0")
    print("There is statistically significant evidence of a linear correlation.")
else:
    print("Result: Fail to reject H0")
    print("There is insufficient evidence of a linear correlation.")

# Save Cleaned Dataset
df.to_csv("cleaned_student_performance.csv", index=False)

print("\nCleaned dataset saved successfully!")