import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os

def preprocess_data():
    # Load datasets
    energy = pd.read_csv("data/raw/electricity.csv")
    weather = pd.read_csv("data/raw/weather.csv")

    # Convert timestamps to datetime
    energy['timestamp'] = pd.to_datetime(energy['timestamp'])
    weather['timestamp'] = pd.to_datetime(weather['timestamp'])

    # Sort by timestamp
    energy = energy.sort_values('timestamp')
    weather = weather.sort_values('timestamp')

    # Merge datasets on timestamp (inner join ensures common times)
        # Align timestamps to the nearest hour to help merging
    energy['timestamp'] = energy['timestamp'].dt.floor('h')
    weather['timestamp'] = weather['timestamp'].dt.floor('h')

    # Merge on timestamp (inner join ensures only matched times)
    merged = pd.merge(energy, weather, on='timestamp', how='inner')

    print(f"After merging: {merged.shape[0]} rows")
    if merged.empty:
        print("⚠️ Warning: No overlapping timestamps found. Check date/time formats.")

    # Select numeric columns for scaling
    numeric_cols = merged.select_dtypes(include=['float64', 'int64']).columns

    scaler = MinMaxScaler()
    merged[numeric_cols] = scaler.fit_transform(merged[numeric_cols])

    # Save processed data
    os.makedirs("data/processed", exist_ok=True)
    merged.to_csv("data/processed/electricity_weather_processed.csv", index=False)

    print(f"✅ Processed data saved: {merged.shape[0]} rows, {merged.shape[1]} columns")

if __name__ == "__main__":
    preprocess_data()
