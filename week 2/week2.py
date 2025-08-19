# 📊 Global Inflation Trends Analysis (EDA)

# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Set visualization style
plt.style.use("seaborn")
sns.set_palette("viridis")

# ==============================
# 2. Load Dataset
# ==============================
# Example dataset: Kaggle IMF/World Bank global inflation
df = pd.read_csv("global_inflation.csv")

# Preview data
print(df.head())
print(df.info())

# ==============================
# 3. Data Cleaning
# ==============================
# Rename columns for consistency
df.rename(columns={
    "Country Name": "country",
    "Year": "year",
    "Inflation Rate (%)": "inflation_rate"
}, inplace=True)

# Convert year to datetime if needed
df["year"] = pd.to_datetime(df["year"], format="%Y")

# Handle missing values
print("Missing values before:", df.isnull().sum())
df["inflation_rate"].fillna(df["inflation_rate"].median(), inplace=True)
print("Missing values after:", df.isnull().sum())

# ==============================
# 4. Descriptive Statistics
# ==============================
print(df.describe())

# Histogram of inflation
plt.figure(figsize=(8,5))
sns.histplot(df["inflation_rate"], bins=30, kde=True)
plt.title("Distribution of Inflation Rates")
plt.xlabel("Inflation Rate (%)")
plt.ylabel("Frequency")
plt.show()

# Boxplot by region (if region column exists)
if "region" in df.columns:
    plt.figure(figsize=(10,6))
    sns.boxplot(x="region", y="inflation_rate", data=df)
    plt.title("Inflation Rate by Region")
    plt.xticks(rotation=45)
    plt.show()

# ==============================
# 5. Bivariate Analysis
# ==============================
if "gdp_growth" in df.columns:
    plt.figure(figsize=(8,6))
    sns.scatterplot(x="gdp_growth", y="inflation_rate", hue="region", data=df)
    plt.title("Inflation vs GDP Growth")
    plt.show()

if "unemployment_rate" in df.columns:
    plt.figure(figsize=(8,6))
    sns.scatterplot(x="unemployment_rate", y="inflation_rate", hue="region", data=df)
    plt.title("Inflation vs Unemployment (Phillips Curve)")
    plt.show()

# ==============================
# 6. Time-Series Analysis
# ==============================
# Global average inflation over years
avg_inflation = df.groupby(df["year"].dt.year)["inflation_rate"].mean()

plt.figure(figsize=(10,6))
avg_inflation.plot(kind="line", marker="o")
plt.title("Global Average Inflation Over Time")
plt.xlabel("Year")
plt.ylabel("Inflation Rate (%)")
plt.show()

# Country-specific trends
top_countries = ["United States", "India", "Brazil", "Germany"]
plt.figure(figsize=(12,6))
for country in top_countries:
    subset = df[df["country"] == country]
    plt.plot(subset["year"], subset["inflation_rate"], marker="o", label=country)

plt.title("Inflation Trends: Selected Countries")
plt.xlabel("Year")
plt.ylabel("Inflation Rate (%)")
plt.legend()
plt.show()

# ==============================
# 7. Country Comparison
# ==============================
# Latest year inflation comparison
latest_year = df["year"].dt.year.max()
latest_data = df[df["year"].dt.year == latest_year]

top_high = latest_data.nlargest(10, "inflation_rate")
top_low = latest_data.nsmallest(10, "inflation_rate")

plt.figure(figsize=(10,6))
sns.barplot(x="inflation_rate", y="country", data=top_high, palette="Reds_r")
plt.title(f"Top 10 Countries with Highest Inflation ({latest_year})")
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(x="inflation_rate", y="country", data=top_low, palette="Greens")
plt.title(f"Top 10 Countries with Lowest Inflation ({latest_year})")
plt.show()

# ==============================
# 8. World Map Visualization
# ==============================
fig = px.choropleth(
    latest_data,
    locations="country",
    locationmode="country names",
    color="inflation_rate",
    hover_name="country",
    color_continuous_scale="RdYlGn_r",
    title=f"Global Inflation Rates ({latest_year})"
)
fig.show()
sns.set_style("whitegrid")