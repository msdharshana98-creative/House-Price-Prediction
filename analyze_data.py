import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
df = housing.frame
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:")
print(df.duplicated().sum())
df = df.drop_duplicates()
print(df.describe(())
df.to_csv("housing_data.csv", index=False)
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], kde=True)
plt.title("House Price Distribution")
plt.savefig("house_price_distribution.png")
plt.show()
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="MedInc", y="MedHouseVal")
plt.title("Income vs House Price")
plt.savefig("income_vs_house_price.png")
plt.show()
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()
print("Data Analysis Completed!")
