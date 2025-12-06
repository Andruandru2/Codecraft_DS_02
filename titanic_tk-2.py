# ============================
# 1. Import Libraries
# ============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
sns.set(style="whitegrid")

# Load dataset
df = pd.read_csv("E://foordeliver//aids//Project//DS tasks//train_tk-2.csv")
df.head()

df.shape
df.info()
df.describe(include="all")

missing = df.isnull().sum().sort_values(ascending=False)
missing
plt.figure(figsize=(10,5))
sns.barplot(x=missing.index, y=missing.values)
plt.xticks(rotation=90)
plt.title("Missing Values per Column")
plt.show()

# Data Cleaning
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
df["Cabin_missing"] = df["Cabin"].isnull().astype(int)

# Feature Engnieering
df["Title"] = df["Name"].apply(lambda x: x.split(",")[1].split(".")[0].strip())
df["Title"].value_counts()
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Exploratory Data Analysis

#Survical Distribution
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# Surivival by gender
sns.barplot(x="Sex", y="Survived", data=df)
plt.title("Survival Rate by Gender")
plt.show()

# Surivival by passenger class
sns.barplot(x="Pclass", y="Survived", data=df)
plt.title("Survival Rate by Passenger Class")
plt.show()

# Age Distribution
sns.histplot(df["Age"], bins=30)
plt.title("Age Distribution")
plt.show()
# Surivial by Age
plt.figure(figsize=(10,5))
sns.kdeplot(data=df, x="Age", hue="Survived", fill=True)
plt.title("Age Distribution: Survived vs Not Survived")
plt.show()

# Survival by family size
sns.barplot(x="FamilySize", y="Survived", data=df)
plt.title("Survival Rate by Family Size")
plt.show()

plt.figure(figsize=(12,5))
sns.barplot(x="Title", y="Survived", data=df)
plt.xticks(rotation=45)
plt.title("Survival Rate by Title")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df[["Survived","Pclass","Age","Fare","FamilySize","Cabin_missing"]].corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()
