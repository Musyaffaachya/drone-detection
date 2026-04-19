# data_generator.py — versi realistis
import numpy as np
import pandas as pd

def generate_drone_signal(n=500):
    frekuensi = np.random.normal(2450, 80, n)   # std lebih besar
    amplitudo  = np.random.normal(0.75, 0.15, n) # ada variasi
    pola_burst = np.random.choice([1,0], n, p=[0.65, 0.35])
    noise      = np.random.normal(0, 0.05, n)   # noise sinyal
    amplitudo  = np.clip(amplitudo + noise, 0, 1)
    return pd.DataFrame({
        'frekuensi': frekuensi,
        'amplitudo': amplitudo,
        'pola_burst': pola_burst,
        'label': np.ones(n, dtype=int)
    })

def generate_noise_signal(n=500):
    frekuensi = np.random.uniform(2300, 5900, n)  # range lebih lebar
    amplitudo  = np.random.uniform(0.3, 0.85, n)   # overlap dgn drone!
    pola_burst = np.random.choice([1,0], n, p=[0.4, 0.6])
    return pd.DataFrame({
        'frekuensi': frekuensi,
        'amplitudo': amplitudo,
        'pola_burst': pola_burst,
        'label': np.zeros(n, dtype=int)
    })

if __name__ == '__main__':
    df = pd.concat([
        generate_drone_signal(800),   # data lebih banyak
        generate_noise_signal(800)
    ]).sample(frac=1).reset_index(drop=True)
    df.to_csv('data/raw/sinyal_simulasi.csv', index=False)
    print(f"Dataset: {len(df)} baris, drone: {df.label.sum()}")
