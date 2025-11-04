import pandas as pd
import numpy as np
import os

def clean_and_engineer():
    data_path = "data/processed/merged_data.csv"
    output_path = "data/processed/cleaned_features.csv"

    # ✅ Load dataset
    data = pd.read_csv(data_path, parse_dates=["timestamp"])
    print(f"✅ Loaded {len(data)} rows and {len(data.columns)} columns")

    # ✅ Sort and handle duplicate timestamps
    data = data.sort_values("timestamp").reset_index(drop=True)

    # Separate numeric and non-numeric columns
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [c for c in data.columns if c not in numeric_cols + ["timestamp"]]

    # ✅ Group by timestamp
    agg_dict = {col: "mean" for col in numeric_cols}
    for col in non_numeric_cols:
        agg_dict[col] = "first"

    data = data.groupby("timestamp", as_index=False).agg(agg_dict)

    # ✅ Create continuous hourly index
    full_time_index = pd.date_range(data["timestamp"].min(), data["timestamp"].max(), freq="h")

    # ✅ Reindex to fill missing hours
    data = data.set_index("timestamp").reindex(full_time_index)
    data.index.name = "timestamp"

    # ✅ Forward-fill missing values
    data = data.ffill().bfill()

    # ✅ Feature engineering
    data["hour"] = data.index.hour
    data["dayofweek"] = data.index.dayofweek
    data["month"] = data.index.month
    data["is_weekend"] = (data["dayofweek"] >= 5).astype(int)

    # ✅ Save cleaned data
    os.makedirs("data/processed", exist_ok=True)
    data.to_csv(output_path)
    print(f"✅ Cleaned data saved to: {output_path}")
    print(f"📊 Final shape: {data.shape}")

if __name__ == "__main__":
    clean_and_engineer()
