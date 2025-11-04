import pandas as pd

# Read electricity and weather data
electricity = pd.read_csv("data/raw/electricity.csv")
weather = pd.read_csv("data/raw/weather.csv")

print("Electricity Data:")
print(electricity.head())

print("\nWeather Data:")
print(weather.head())
