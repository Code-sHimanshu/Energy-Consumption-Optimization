import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def exploratory_data_analysis():
    # Load cleaned data
    data_path = "data/processed/cleaned_features.csv"
    data = pd.read_csv(data_path, parse_dates=["timestamp"])
    print(f"✅ Loaded cleaned data: {data.shape[0]} rows and {data.shape[1]} columns")

    # Create reports directory if not exists
    os.makedirs("reports/figures", exist_ok=True)

    # --- 1. Check for missing values
    missing = data.isnull().sum().sum()
    print(f"🔍 Total missing values in dataset: {missing}")

    # --- 2. Plot energy consumption over time
    energy_cols = [col for col in data.columns if "energy" in col.lower()]
    if energy_cols:
        plt.figure(figsize=(12, 5))
        for col in energy_cols:
            plt.plot(data["timestamp"], data[col], label=col)
        plt.xlabel("Time")
        plt.ylabel("Energy Consumption (kWh)")
        plt.title("Energy Consumption Over Time")
        plt.legend()
        plt.tight_layout()
        plt.savefig("reports/figures/energy_over_time.png")
        plt.close()
        print("📊 Saved: reports/figures/energy_over_time.png")
    else:
        print("⚠ No energy-related columns found for time plot.")

    # --- 3. Correlation heatmap for numeric columns
    numeric_cols = data.select_dtypes(include=["float64", "int64"]).columns
    corr = data[numeric_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png")
    plt.close()
    print("📈 Saved: reports/figures/correlation_heatmap.png")

    # --- 4. Distribution of key weather features
    weather_cols = [col for col in data.columns if any(x in col.lower() for x in ["temp", "humidity", "wind"])]
    for col in weather_cols:
        plt.figure(figsize=(6, 4))
        sns.histplot(data[col], kde=True)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(f"reports/figures/{col}_distribution.png")
        plt.close()
    print(f"🌦 Saved distributions for {len(weather_cols)} weather features.")

    print("✅ EDA completed successfully.")

if __name__ == "__main__":
    exploratory_data_analysis()
