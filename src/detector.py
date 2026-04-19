# detector.py — versi perbandingan algoritma
# Membandingkan Random Forest vs SVM vs KNN
# Dilengkapi cross-validation 5-fold dan confusion matrix
#
# Jalankan: python src/detector.py
# Output  : - Tabel perbandingan akurasi 3 algoritma
#           - Confusion matrix tersimpan di data/models/
#           - Model terbaik tersimpan di data/models/model_drone.pkl

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, aman di server/terminal
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble       import RandomForestClassifier
from sklearn.svm            import SVC
from sklearn.neighbors      import KNeighborsClassifier
from sklearn.preprocessing  import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics        import (classification_report, confusion_matrix,
                                    accuracy_score, f1_score)

# ──────────────────────────────────────────────
# KONFIGURASI
# ──────────────────────────────────────────────
DATA_PATH   = "data/raw/sinyal_simulasi.csv"
MODEL_DIR   = "data/models"
FITUR       = ["frekuensi", "amplitudo", "pola_burst"]
LABEL       = "label"
TEST_SIZE   = 0.2
RANDOM_SEED = 42
K_FOLD      = 5        # jumlah lipatan cross-validation

os.makedirs(MODEL_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. MUAT DATA
# ──────────────────────────────────────────────
def muat_data(path: str):
    """Muat dataset dan pisahkan fitur (X) dengan label (y)."""
    df = pd.read_csv(path)
    X  = df[FITUR]
    y  = df[LABEL]
    print(f"[DATA] {len(df)} baris dimuat.")
    print(f"       Drone : {y.sum()} sampel")
    print(f"       Bukan : {(y == 0).sum()} sampel")
    return X, y


# ──────────────────────────────────────────────
# 2. NORMALISASI
# ──────────────────────────────────────────────
def buat_scaler(X_train):
    """
    Normalisasi data ke rentang mean=0, std=1.
    WAJIB untuk SVM dan KNN karena keduanya sensitif terhadap skala.
    Random Forest tidak memerlukan normalisasi, tapi tidak masalah jika dinormalisasi.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


# ──────────────────────────────────────────────
# 3. DEFINISI MODEL
# ──────────────────────────────────────────────
def buat_model():
    """
    Kembalikan dict berisi 3 model yang akan dibandingkan.
    Setiap model menggunakan parameter standar yang umum dipakai.
    """
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,   # 100 pohon keputusan
            random_state=RANDOM_SEED
        ),
        "SVM": SVC(
            kernel="rbf",       # kernel non-linear untuk data sinyal
            C=1.0,              # parameter regularisasi
            probability=True,   # agar bisa menghasilkan probabilitas
            random_state=RANDOM_SEED
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,      # lihat 7 tetangga terdekat (ganjil hindari seri)
            metric="euclidean"  # ukuran jarak antar titik data
        )
    }


# ──────────────────────────────────────────────
# 4. CROSS-VALIDATION 5-FOLD
# ──────────────────────────────────────────────
def cross_validate_semua(models: dict, X, y) -> dict:
    """
    Jalankan cross-validation 5-fold untuk setiap model.

    StratifiedKFold memastikan proporsi kelas drone/bukan drone
    tetap seimbang di setiap fold — penting untuk dataset yang mungkin
    tidak sempurna seimbang.

    Return: dict berisi mean dan std akurasi tiap model.
    """
    print("\n" + "="*50)
    print("  CROSS-VALIDATION 5-FOLD")
    print("="*50)

    cv_strategy = StratifiedKFold(n_splits=K_FOLD, shuffle=True,
                                  random_state=RANDOM_SEED)
    hasil_cv = {}

    for nama, model in models.items():
        scores = cross_val_score(
            model, X, y,
            cv=cv_strategy,
            scoring="accuracy"
        )
        hasil_cv[nama] = {
            "scores" : scores,
            "mean"   : scores.mean(),
            "std"    : scores.std()
        }
        print(f"\n  {nama}")
        print(f"  Tiap fold : {[f'{s:.3f}' for s in scores]}")
        print(f"  Rata-rata : {scores.mean():.4f} ± {scores.std():.4f}")

    return hasil_cv


# ──────────────────────────────────────────────
# 5. TRAINING & EVALUASI PADA TEST SET
# ──────────────────────────────────────────────
def latih_dan_evaluasi(models: dict, X_train, X_test, y_train, y_test,
                       scaler: StandardScaler) -> dict:
    """
    Latih setiap model lalu evaluasi pada test set.
    Catat accuracy, f1-score, dan confusion matrix masing-masing.
    """
    print("\n" + "="*50)
    print("  EVALUASI PADA TEST SET (80/20 split)")
    print("="*50)

    # Data yang sudah dinormalisasi (untuk SVM dan KNN)
    X_train_sc = scaler.transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    hasil = {}

    for nama, model in models.items():
        # Random Forest tidak butuh normalisasi,
        # SVM dan KNN butuh data ternormalisasi
        if nama == "Random Forest":
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            model.fit(X_train_sc, y_train)
            y_pred = model.predict(X_test_sc)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="weighted")
        cm  = confusion_matrix(y_test, y_pred)

        hasil[nama] = {
            "model"    : model,
            "y_pred"   : y_pred,
            "accuracy" : acc,
            "f1_score" : f1,
            "cm"       : cm
        }

        print(f"\n{'─'*40}")
        print(f"  {nama.upper()}")
        print(f"{'─'*40}")
        print(classification_report(
            y_test, y_pred,
            target_names=["Bukan Drone", "Drone"]
        ))

    return hasil


# ──────────────────────────────────────────────
# 6. VISUALISASI CONFUSION MATRIX
# ──────────────────────────────────────────────
def plot_confusion_matrix(hasil: dict, simpan_ke: str):
    """
    Buat satu gambar berisi 3 confusion matrix berdampingan,
    satu untuk setiap algoritma.

    Warna biru tua = nilai tinggi (prediksi banyak dan benar).
    Kita ingin diagonal utama berwarna gelap (banyak prediksi benar)
    dan kotak FN (pojok kiri bawah) berwarna terang (sedikit miss).
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Confusion Matrix Perbandingan Algoritma\nDrone Detection System",
        fontsize=14, fontweight="bold", y=1.02
    )

    label_kelas = ["Bukan Drone", "Drone"]

    for ax, (nama, data) in zip(axes, hasil.items()):
        cm   = data["cm"]
        acc  = data["accuracy"]
        f1   = data["f1_score"]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=label_kelas,
            yticklabels=label_kelas,
            ax=ax,
            linewidths=0.5
        )
        ax.set_title(
            f"{nama}\nAkurasi: {acc:.1%}  |  F1: {f1:.3f}",
            fontsize=11, pad=12
        )
        ax.set_xlabel("Prediksi Model", fontsize=10)
        ax.set_ylabel("Kondisi Sebenarnya", fontsize=10)

        # Beri label pada setiap sel: TP, TN, FP, FN
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                ax.text(
                    j + 0.5, i + 0.75,
                    f"({labels[i][j]})",
                    ha="center", va="center",
                    fontsize=8, color="gray"
                )

    plt.tight_layout()
    path_gambar = os.path.join(simpan_ke, "confusion_matrix_perbandingan.png")
    plt.savefig(path_gambar, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[GAMBAR] Confusion matrix tersimpan: {path_gambar}")


# ──────────────────────────────────────────────
# 7. VISUALISASI PERBANDINGAN AKURASI CV
# ──────────────────────────────────────────────
def plot_perbandingan_cv(hasil_cv: dict, simpan_ke: str):
    """
    Bar chart perbandingan akurasi cross-validation.
    Error bar menunjukkan standar deviasi (±) — semakin kecil
    semakin konsisten model tersebut.
    """
    nama_model = list(hasil_cv.keys())
    means      = [hasil_cv[n]["mean"] for n in nama_model]
    stds       = [hasil_cv[n]["std"]  for n in nama_model]
    warna      = ["#2196F3", "#FF9800", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        nama_model, means,
        color=warna, alpha=0.85,
        yerr=stds, capsize=8,
        error_kw={"elinewidth": 2, "ecolor": "black"}
    )

    # Tambahkan angka di atas tiap bar
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.005,
            f"{mean:.4f}\n±{std:.4f}",
            ha="center", va="bottom",
            fontsize=10, fontweight="bold"
        )

    ax.set_title(
        f"Perbandingan Akurasi Cross-Validation ({K_FOLD}-Fold)\nDrone Detection System",
        fontsize=13, fontweight="bold"
    )
    ax.set_ylabel("Akurasi", fontsize=11)
    ax.set_ylim(0.7, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    plt.tight_layout()
    path_gambar = os.path.join(simpan_ke, "perbandingan_akurasi_cv.png")
    plt.savefig(path_gambar, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[GAMBAR] Grafik perbandingan tersimpan: {path_gambar}")


# ──────────────────────────────────────────────
# 8. RINGKASAN AKHIR & PILIH MODEL TERBAIK
# ──────────────────────────────────────────────
def ringkasan(hasil_eval: dict, hasil_cv: dict) -> str:
    """
    Cetak tabel ringkasan dan tentukan model terbaik
    berdasarkan kombinasi akurasi test set dan CV.
    """
    print("\n" + "="*50)
    print("  RINGKASAN PERBANDINGAN ALGORITMA")
    print("="*50)
    print(f"  {'Algoritma':<18} {'Akurasi':<12} {'F1-Score':<12} {'CV Mean':<12} {'CV Std'}")
    print(f"  {'─'*18} {'─'*11} {'─'*11} {'─'*11} {'─'*8}")

    skor_gabungan = {}

    for nama in hasil_eval:
        acc  = hasil_eval[nama]["accuracy"]
        f1   = hasil_eval[nama]["f1_score"]
        cv_m = hasil_cv[nama]["mean"]
        cv_s = hasil_cv[nama]["std"]

        # Skor gabungan: 50% akurasi test + 50% CV mean - penalti std
        skor_gabungan[nama] = (acc * 0.5) + (cv_m * 0.5) - (cv_s * 0.2)

        print(f"  {nama:<18} {acc:<12.4f} {f1:<12.4f} {cv_m:<12.4f} {cv_s:.4f}")

    terbaik = max(skor_gabungan, key=skor_gabungan.get)
    print(f"\n  Model terbaik : {terbaik}")
    print(f"  Skor gabungan : {skor_gabungan[terbaik]:.4f}")
    return terbaik


# ──────────────────────────────────────────────
# 9. SIMPAN MODEL TERBAIK
# ──────────────────────────────────────────────
def simpan_model(nama_terbaik: str, hasil_eval: dict,
                 scaler: StandardScaler, hasil_cv: dict):
    """
    Simpan model terbaik ke file .pkl beserta metadata lengkap.
    Scaler ikut disimpan karena diperlukan saat inferensi SVM/KNN.
    """
    model_obj = hasil_eval[nama_terbaik]["model"]

    payload = {
        "nama_model"     : nama_terbaik,
        "model"          : model_obj,
        "scaler"         : scaler,          # selalu simpan scaler
        "butuh_scaling"  : nama_terbaik != "Random Forest",
        "fitur"          : FITUR,
        "akurasi_test"   : hasil_eval[nama_terbaik]["accuracy"],
        "f1_score"       : hasil_eval[nama_terbaik]["f1_score"],
        "cv_mean"        : hasil_cv[nama_terbaik]["mean"],
        "cv_std"         : hasil_cv[nama_terbaik]["std"],
        "semua_hasil"    : {
            n: {
                "akurasi_test": hasil_eval[n]["accuracy"],
                "f1_score"    : hasil_eval[n]["f1_score"],
                "cv_mean"     : hasil_cv[n]["mean"],
                "cv_std"      : hasil_cv[n]["std"],
            }
            for n in hasil_eval
        }
    }

    path_pkl = os.path.join(MODEL_DIR, "model_drone.pkl")
    with open(path_pkl, "wb") as f:
        pickle.dump(payload, f)

    print(f"\n[MODEL] '{nama_terbaik}' tersimpan: {path_pkl}")
    print(f"        Akurasi test : {payload['akurasi_test']:.4f}")
    print(f"        CV mean      : {payload['cv_mean']:.4f} ± {payload['cv_std']:.4f}")


# ──────────────────────────────────────────────
# 10. FUNGSI PREDIKSI (dipakai alert.py & dashboard.py)
# ──────────────────────────────────────────────
def prediksi(sinyal: dict) -> dict:
    """
    Fungsi prediksi untuk satu sinyal masuk.
    Kompatibel dengan alert.py dan dashboard.py yang sudah ada.

    Parameter:
        sinyal (dict): {'frekuensi': float, 'amplitudo': float, 'pola_burst': int}

    Return:
        dict: {'terdeteksi': bool, 'confidence': float, 'label': str, 'model': str}
    """
    path_pkl = os.path.join(MODEL_DIR, "model_drone.pkl")
    with open(path_pkl, "rb") as f:
        payload = pickle.load(f)

    model         = payload["model"]
    scaler        = payload["scaler"]
    butuh_scaling = payload["butuh_scaling"]

    df = pd.DataFrame([sinyal])[FITUR]

    if butuh_scaling:
        df_input = scaler.transform(df)
    else:
        df_input = df.values

    pred = model.predict(df_input)[0]
    prob = model.predict_proba(df_input)[0]
    conf = round(float(prob[pred]) * 100, 1)

    return {
        "terdeteksi" : bool(pred),
        "confidence" : conf,
        "label"      : "DRONE" if pred else "AMAN",
        "model"      : payload["nama_model"]
    }


# ──────────────────────────────────────────────
# MAIN — jalankan semua tahap secara berurutan
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  DRONE DETECTION — PERBANDINGAN ALGORITMA")
    print("="*50)

    # 1. Muat data
    X, y = muat_data(DATA_PATH)

    # 2. Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\n[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

    # 3. Buat scaler dari data training saja
    scaler = buat_scaler(X_train)

    # 4. Definisi model
    models = buat_model()

    # 5. Cross-validation 5-fold (gunakan seluruh data X, y)
    hasil_cv = cross_validate_semua(models, X, y)

    # 6. Latih dan evaluasi pada test set
    #    (buat ulang models karena cv sudah mengubah state internal)
    models = buat_model()
    hasil_eval = latih_dan_evaluasi(
        models, X_train, X_test, y_train, y_test, scaler
    )

    # 7. Visualisasi confusion matrix
    plot_confusion_matrix(hasil_eval, MODEL_DIR)

    # 8. Visualisasi perbandingan akurasi CV
    plot_perbandingan_cv(hasil_cv, MODEL_DIR)

    # 9. Ringkasan dan pilih model terbaik
    nama_terbaik = ringkasan(hasil_eval, hasil_cv)

    # 10. Simpan model terbaik
    simpan_model(nama_terbaik, hasil_eval, scaler, hasil_cv)

    print("\n[SELESAI] Semua proses berhasil.")
    print(f"          Cek folder {MODEL_DIR}/ untuk file gambar dan model.")
