import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('dnetflix.csv', sep=';')

# Isi nilai kosong pada kolom country
df['country'] = df['country'].fillna('Unknown')

# Pisahkan negara yang lebih dari satu (misalnya: USA, Canada)
df['country_split'] = df['country'].str.split(', ')

# =======================
# 🔹 1. Hitung Movie per Negara
# =======================
df_movie = df[df['type'] == 'Movie']
movie_counts = df_movie.explode('country_split')['country_split'].value_counts()

print("=== TOTAL MOVIE PER NEGARA ===")
print(movie_counts)

# Total movie keseluruhan
print("\nTOTAL MOVIE KESELURUHAN:", movie_counts.sum())

# Grafik Movie
plt.figure(figsize=(14, 8))
movie_counts.plot(kind='bar')
plt.title('Total Movie per Negara (Semua Negara)')
plt.xlabel('Negara')
plt.ylabel('Jumlah Movie')
plt.tight_layout()
plt.show()


# =======================
# 🔹 2. Hitung TV Show per Negara
# =======================
df_tv = df[df['type'] == 'TV Show']
tv_counts = df_tv.explode('country_split')['country_split'].value_counts()

print("\n=== TOTAL TV SHOW PER NEGARA ===")
print(tv_counts)

# Total TV Show keseluruhan
print("\nTOTAL TV SHOW KESELURUHAN:", tv_counts.sum())

# Grafik TV Show
plt.figure(figsize=(14, 8))
tv_counts.plot(kind='bar')
plt.title('Total TV Show per Negara (Semua Negara)')
plt.xlabel('Negara')
plt.ylabel('Jumlah TV Show')
plt.tight_layout()
plt.show()
