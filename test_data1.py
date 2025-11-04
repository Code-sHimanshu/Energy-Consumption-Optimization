import pandas as pd

energy = pd.read_csv("data/raw/electricity.csv")
weather = pd.read_csv("data/raw/weather.csv")

print("Energy timestamps sample:", energy['timestamp'].head())
print("Weather timestamps sample:", weather['timestamp'].head())
