# 🛡️ Drone Detection System
### Sistem Deteksi Drone Berbasis RF dan Machine Learning | RF-Based Drone Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?style=flat-square&logo=scikit-learn)
![RTL-SDR](https://img.shields.io/badge/RTL--SDR-Blog%20V4-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active%20Development-brightgreen?style=flat-square)

**Tugas Akhir — D4 Rekayasa Keamanan Siber**  
**Politeknik Negeri Cilacap — 2025**

[🇮🇩 Bahasa Indonesia](#bahasa-indonesia) · [🇬🇧 English](#english)

</div>

---

## 🇮🇩 Bahasa Indonesia

### Tentang Proyek

Sistem deteksi drone berbasis analisis sinyal Radio Frequency (RF) menggunakan perangkat RTL-SDR Blog V4 yang terjangkau dan algoritma Machine Learning. Sistem mampu mendeteksi keberadaan drone secara realtime, menampilkan hasil di dashboard web, dan mengirimkan notifikasi peringatan melalui Telegram Bot.

Proyek ini dikembangkan sebagai Tugas Akhir Program Studi D4 Rekayasa Keamanan Siber, Politeknik Negeri Cilacap.

### ✨ Fitur Utama

- **Deteksi Realtime** — analisis sinyal RF pada frekuensi 2,4 GHz dan 5,8 GHz
- **Machine Learning** — perbandingan Random Forest, SVM, dan KNN dengan cross-validation 5-fold
- **Dashboard Web** — antarmuka pemantauan berbasis Flask dengan grafik confidence history
- **Alert Telegram** — notifikasi push ke HP saat drone terdeteksi
- **Mode Simulasi** — dapat dijalankan tanpa hardware RTL-SDR untuk pengembangan
- **Akurasi Tinggi** — Random Forest mencapai 94,37% (CV mean) pada data simulasi

### 📊 Hasil Perbandingan Algoritma

| Algoritma | Akurasi Test | CV Mean | CV Std | F1-Score |
|-----------|-------------|---------|--------|----------|
| **Random Forest** ⭐ | 94.06% | **94.37%** | ±0.95% | 0.9406 |
| SVM | 94.69% | 92.44% | ±0.50% | 0.9468 |
| KNN | 94.69% | 93.62% | ±0.78% | 0.9468 |

> Random Forest dipilih sebagai model utama berdasarkan konsistensi CV tertinggi, bukan hanya akurasi test set sesaat.

### 🏗️ Arsitektur Sistem

```
Sinyal RF dari Udara
        │
        ▼
┌───────────────┐
│ RTL-SDR V4    │  ← Akuisisi sinyal 2.4/5.8 GHz
└───────┬───────┘
        │ Sample IQ
        ▼
┌───────────────┐
│ sdr_reader.py │  ← Ekstraksi fitur (FFT, amplitudo, burst)
└───────┬───────┘
        │ dict sinyal
        ▼
┌───────────────┐
│ detector.py   │  ← Klasifikasi Random Forest
│ model .pkl    │
└───────┬───────┘
        │ hasil deteksi
       ┌┴──────────────┐
       │               │
       ▼               ▼
┌─────────────┐  ┌──────────────┐
│ dashboard   │  │   alert.py   │
│ Flask (web) │  │  Telegram 📱 │
└─────────────┘  └──────────────┘
```

### 📁 Struktur Folder

```
drone-detection/
│
├── data/
│   ├── raw/                  # Dataset sinyal CSV
│   ├── processed/            # Data hasil preprocessing
│   └── models/               # Model ML tersimpan (.pkl) + grafik
│
├── src/
│   ├── data_generator.py     # Pembangkit data sinyal simulasi
│   ├── feature_extractor.py  # Ekstraksi fitur dari sinyal
│   ├── detector.py           # Training & perbandingan 3 algoritma
│   ├── sdr_reader.py         # Pembaca sinyal RTL-SDR (+ mode simulasi)
│   ├── alert.py              # Notifikasi Telegram
│   └── dashboard.py          # Web dashboard Flask
│
├── templates/
│   └── index.html            # Tampilan dashboard
│
├── requirements.txt
└── README.md
```

### 🚀 Cara Menjalankan

#### Prasyarat

```bash
# Clone repositori
git clone https://github.com/Musyaffaachya/drone-detection.git
cd drone-detection

# Buat virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependensi
pip install -r requirements.txt
```

#### Fase 1 — Mode Simulasi (tanpa hardware)

```bash
# 1. Generate dataset simulasi
python src/data_generator.py

# 2. Training & bandingkan 3 algoritma
python src/detector.py

# 3. Test sistem notifikasi Telegram
#    (isi TOKEN dan CHAT_ID di src/alert.py terlebih dahulu)
python src/alert.py

# 4. Jalankan dashboard web
python src/dashboard.py
# Buka browser: http://localhost:5000
```

#### Fase 2 — Mode Hardware (dengan RTL-SDR)

```bash
# Install driver RTL-SDR
sudo apt install librtlsdr-dev rtl-sdr
pip install pyrtlsdr

# Blacklist driver DVB-T bawaan Linux
echo 'blacklist dvb_usb_rtl28xxu' | sudo tee /etc/modprobe.d/blacklist-rtl.conf

# Test hardware
rtl_test

# Aktifkan mode hardware di sdr_reader.py
# Ganti: USE_SIMULATION = False

# Jalankan monitoring realtime
python src/sdr_reader.py
```

### ⚙️ Konfigurasi

**1. Telegram Alert** — edit `src/alert.py`:
```python
TELEGRAM_TOKEN = "token_dari_botfather"
CHAT_ID        = "chat_id_kamu"
```

**2. Frekuensi monitoring** — edit `src/sdr_reader.py`:
```python
CENTER_FREQ_HZ = 2_450_000_000   # 2.45 GHz (default)
USE_SIMULATION = False            # True = simulasi, False = hardware
```

### 📦 Dependensi

```
numpy==1.26.4
pandas==2.2.1
scikit-learn==1.4.1
flask==3.0.2
requests==2.31.0
matplotlib==3.8.3
seaborn==0.13.2
pyrtlsdr==0.3.0      # install saat RTL-SDR sudah tiba
```

### 🗺️ Roadmap

- [x] Fase 1 — Data generator & model ML simulasi
- [x] Fase 1 — Perbandingan Random Forest vs SVM vs KNN
- [x] Fase 1 — Dashboard web Flask realtime
- [x] Fase 1 — Integrasi notifikasi Telegram
- [x] Fase 1 — `sdr_reader.py` dengan mode simulasi
- [ ] Fase 2 — Integrasi RTL-SDR Blog V4 hardware
- [ ] Fase 2 — Rekam dataset sinyal drone nyata
- [ ] Fase 2 — Retrain model dengan data nyata
- [ ] Fase 3 — Deteksi visual tambahan dengan YOLOv8
- [ ] Fase 3 — Deploy ke Raspberry Pi (portable)

### 📄 Lisensi

Proyek ini dilisensikan di bawah [MIT License](LICENSE).

### 👤 Penulis

**[Musyaffa achya]**  
D4 Rekayasa Keamanan Siber  
Politeknik Negeri Cilacap  
📧 [musyaffaachya@gmail.com]

---

## 🇬🇧 English

### About

An RF-based drone detection system using an affordable RTL-SDR Blog V4 and Machine Learning algorithms. The system detects drones in real-time, displays results on a web dashboard, and sends push notifications via Telegram Bot.

Developed as a Final Project (Tugas Akhir) for the D4 Cyber Security Engineering study program at Politeknik Negeri Cilacap.

### ✨ Key Features

- **Real-time Detection** — RF signal analysis at 2.4 GHz and 5.8 GHz
- **Machine Learning** — Random Forest, SVM, and KNN comparison with 5-fold cross-validation
- **Web Dashboard** — Flask-based monitoring interface with confidence history chart
- **Telegram Alert** — push notification to mobile when drone is detected
- **Simulation Mode** — runs without RTL-SDR hardware for development purposes
- **High Accuracy** — Random Forest achieves 94.37% CV mean on simulation data

### 📊 Algorithm Comparison Results

| Algorithm | Test Accuracy | CV Mean | CV Std | F1-Score |
|-----------|--------------|---------|--------|----------|
| **Random Forest** ⭐ | 94.06% | **94.37%** | ±0.95% | 0.9406 |
| SVM | 94.69% | 92.44% | ±0.50% | 0.9468 |
| KNN | 94.69% | 93.62% | ±0.78% | 0.9468 |

> Random Forest was selected as the primary model based on its highest CV consistency, not just the instantaneous test set accuracy.

### 🚀 Quick Start

```bash
# Clone and setup
git clone https://github.com/Musyaffaachya/drone-detection.git
cd drone-detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run simulation mode (no hardware needed)
python src/data_generator.py   # generate simulation dataset
python src/detector.py          # train & compare 3 algorithms
python src/dashboard.py         # start web dashboard at localhost:5000
```

### 🔧 Hardware Setup (RTL-SDR)

```bash
# Install RTL-SDR driver
sudo apt install librtlsdr-dev rtl-sdr
pip install pyrtlsdr

# Blacklist default DVB-T driver
echo 'blacklist dvb_usb_rtl28xxu' | sudo tee /etc/modprobe.d/blacklist-rtl.conf

# Verify hardware
rtl_test

# Enable hardware mode in sdr_reader.py
USE_SIMULATION = False
```

### 🗺️ Roadmap

- [x] Phase 1 — Simulation data generator & ML model
- [x] Phase 1 — Algorithm comparison (RF vs SVM vs KNN)
- [x] Phase 1 — Real-time Flask web dashboard
- [x] Phase 1 — Telegram notification integration
- [x] Phase 1 — `sdr_reader.py` with simulation fallback
- [ ] Phase 2 — RTL-SDR Blog V4 hardware integration
- [ ] Phase 2 — Real drone RF signal dataset collection
- [ ] Phase 2 — Model retraining with real-world data
- [ ] Phase 3 — Visual detection add-on with YOLOv8
- [ ] Phase 3 — Raspberry Pi deployment (portable)

### 📚 References

Research references used in this project:

1. Ezuma et al. (2020). Detection and Classification of UAVs Using RF Fingerprints. *IEEE Open Journal of the Communications Society.*
2. Allahham et al. (2019). DroneRF Dataset. *Data in Brief.*
3. Mrabet et al. (2024). Machine Learning Algorithms for Drone Detection. *Frontiers in Communications and Networks.*
4. Glüge et al. (2024). Robust Low-Cost Drone Detection Using CNNs. *IEEE Journal of Radio Frequency Identification.*
5. Fu et al. (2020). Low-Complexity Portable Passive Drone Surveillance via SDR. *IEEE Communications Magazine.*

### 📄 License

This project is licensed under the [MIT License](LICENSE).

### 👤 Author

**[Musyaffa achya]**  
D4 Cyber Security Engineering  
Politeknik Negeri Cilacap  
📧 [musyaffaachya@email.com]

---

<div align="center">

⭐ **Star this repo if you find it useful!**

Made with ❤️ for Final Project — Politeknik Negeri Cilacap 2025

</div>
# drone-detection
# drone-detection
