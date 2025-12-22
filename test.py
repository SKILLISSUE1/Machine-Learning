import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================================================
# 1. LOAD DATASET
# ================================================
df = pd.read_csv('dnetflix.csv', sep=';')
df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
df['year_added'] = df['date_added'].dt.year

df_all = df.copy()

# Hitung jumlah pertumbuhan konten per tahun
growth = df_all.groupby(['year_added', 'type']).size().unstack(fill_value=0)

print("\n=== DATA PERTUMBUHAN PER TAHUN (2008–2021) ===")
print(growth)

# ================================================
# 2. EXPONENTIAL SMOOTHING MANUAL (alpha = 0.7)
# ================================================
alpha = 0.7
years = growth.index.values

movie_series = growth['Movie'].values
tv_series = growth['TV Show'].values

def exponential_smoothing(series, alpha):
    smoothed = [series[0]]
    print("\n=== DETAIL PERHITUNGAN SMOOTHING ===")
    print(f"Tahun pertama: {series[0]} (nilai awal)")
    
    for i in range(1, len(series)):
        smooth_val = alpha * series[i] + (1 - alpha) * smoothed[i-1]
        smoothed.append(smooth_val)
        print(f"Data tahun ke-{i}: {series[i]} | Smoothed: {smooth_val}")
    
    return np.array(smoothed)

# Smoothing movie & tv_show
movie_smoothed = exponential_smoothing(movie_series, alpha)
tv_smoothed = exponential_smoothing(tv_series, alpha)

# ================================================
# 3. FORECAST 2022–2024
# ================================================
future_years = [2022, 2023, 2024]

def forecast_next(smoothed_last, actual_last, alpha):
    return alpha * actual_last + (1 - alpha) * smoothed_last

print("\n=== FORECAST 2022–2024 ===")

movie_forecasts = []
tv_forecasts = []

last_movie_actual = movie_series[-1]
last_movie_smooth = movie_smoothed[-1]

last_tv_actual = tv_series[-1]
last_tv_smooth = tv_smoothed[-1]

for y in future_years:
    f_movie = forecast_next(last_movie_smooth, last_movie_actual, alpha)
    f_tv = forecast_next(last_tv_smooth, last_tv_actual, alpha)

    print(f"{y} | Movie forecast: {f_movie} | TV Show forecast: {f_tv}")

    movie_forecasts.append(f_movie)
    tv_forecasts.append(f_tv)

    last_movie_smooth = f_movie
    last_tv_smooth = f_tv

# ================================================
# 4. GRAFIK 1: DATA AKTUAL
# ================================================
plt.figure(figsize=(10,5))
plt.plot(years, movie_series, marker="o", label="Movie (Actual)")
plt.plot(years, tv_series, marker="o", label="TV Show (Actual)")
plt.title("PERTUMBUHAN KONTEN NETFLIX (MOVIE VS TV SHOW) 2008–2021")
plt.xlabel("Tahun")
plt.ylabel("Jumlah Konten")
plt.grid(True)
plt.legend()
plt.show()

# ================================================
# 5. GRAFIK 2: SMOOTHING + FORECAST
# ================================================
plt.figure(figsize=(10,5))

# Movie
plt.plot(years, movie_series, marker="o", label="Movie (Actual)")
plt.plot(years, movie_smoothed, "--", label=f"Movie (ES α={alpha})")
plt.plot(future_years, movie_forecasts, "s--", label="Movie Forecast 2022-2024")

# TV Show
plt.plot(years, tv_series, marker="o", label="TV Show (Actual)")
plt.plot(years, tv_smoothed, "--", label=f"TV Show (ES α={alpha})")
plt.plot(future_years, tv_forecasts, "s--", label="TV Show Forecast 2022-2024")

plt.title("EXPONENTIAL SMOOTHING & FORECASTING KONTEN NETFLIX (2022–2024)")
plt.xlabel("Tahun")
plt.ylabel("Jumlah Konten")
plt.grid(True)
plt.legend()
plt.show()

# ================================================
# 6. EVALUASI MODEL (IN-SAMPLE ERROR)
# ================================================

def mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))

def mse(actual, predicted):
    return np.mean((actual - predicted) ** 2)

def rmse(actual, predicted):
    return np.sqrt(mse(actual, predicted))

# Abaikan tahun pertama
movie_mae = mae(movie_series[1:], movie_smoothed[1:])
movie_mse = mse(movie_series[1:], movie_smoothed[1:])
movie_rmse = rmse(movie_series[1:], movie_smoothed[1:])

tv_mae = mae(tv_series[1:], tv_smoothed[1:])
tv_mse = mse(tv_series[1:], tv_smoothed[1:])
tv_rmse = rmse(tv_series[1:], tv_smoothed[1:])

print("\n=== EVALUASI MODEL (IN-SAMPLE) ===")
print(f"Movie  → MAE: {movie_mae}, MSE: {movie_mse}, RMSE: {movie_rmse}")
print(f"TV Show→ MAE: {tv_mae}, MSE: {tv_mse}, RMSE: {tv_rmse}")
