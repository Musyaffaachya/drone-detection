# alert.py — Final Version
# Sistem notifikasi Telegram untuk Drone Detection
# Cara pakai:
#   python src/alert.py          (untuk test)
#   from alert import kirim_alert, deteksi_dan_kirim_alert  (import di file lain)

import os
import pickle
import requests
import numpy as np
import pandas as pd
import time
from datetime import datetime

# ──────────────────────────────────────────────
# PATH — otomatis menyesuaikan dari mana dijalankan
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKL_PATH = os.path.join(BASE_DIR, "data", "models", "model_drone.pkl")

# ──────────────────────────────────────────────
# KONFIGURASI TELEGRAM
# ──────────────────────────────────────────────
TELEGRAM_TOKEN = "8485593518:AAEqcnLIArsPTa_XfdAP4sGwRIeMTIhaJYs"
CHAT_ID        = "6844665957"
BASE_URL       = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"


def kirim_alert(info: dict):
    waktu = datetime.now().strftime("%H:%M:%S — %d/%m/%Y")
    conf  = info.get("confidence", 0)

    if conf >= 90:
        level, ikon = "BAHAYA TINGGI", "🔴"
    elif conf >= 75:
        level, ikon = "WASPADA",       "🟡"
    else:
        level, ikon = "PERHATIAN",     "🟠"

    pesan = (
        f"{ikon} *DRONE TERDETEKSI — {level}*\n"
        f"{'─' * 28}\n"
        f"🕐 Waktu     : `{waktu}`\n"
        f"📊 Keyakinan : `{conf:.1f}%`\n"
        f"📡 Frekuensi : `{info.get('frekuensi', '-')} MHz`\n"
        f"⚡ Amplitudo  : `{info.get('amplitudo', '-')} V`\n"
        f"📶 Pola burst : `{'Ya' if info.get('pola_burst') else 'Tidak'}`\n"
        f"{'─' * 28}\n"
        f"_Drone Detection System v1.0_"
    )
    return _kirim_pesan(pesan)


def kirim_status(pesan_teks: str):
    return _kirim_pesan(pesan_teks)


def kirim_laporan_harian(total: int, terdeteksi: int):
    waktu  = datetime.now().strftime("%d/%m/%Y %H:%M")
    persen = (terdeteksi / total * 100) if total > 0 else 0
    aman   = total - terdeteksi

    pesan = (
        f"📋 *LAPORAN HARIAN*\n"
        f"{'─' * 28}\n"
        f"🕐 Waktu       : `{waktu}`\n"
        f"🔍 Total scan  : `{total}`\n"
        f"🔴 Drone       : `{terdeteksi}` ({persen:.1f}%)\n"
        f"🟢 Aman        : `{aman}`\n"
        f"{'─' * 28}\n"
        f"_Drone Detection System v1.0_"
    )
    return _kirim_pesan(pesan)


def _kirim_pesan(teks: str) -> bool:
    try:
        url  = f"{BASE_URL}/sendMessage"
        data = {
            "chat_id"    : CHAT_ID,
            "text"       : teks,
            "parse_mode" : "Markdown"
        }
        resp = requests.post(url, data=data, timeout=10)
        resp.raise_for_status()

        if resp.json().get("ok"):
            print(f"[ALERT] Pesan terkirim: {datetime.now().strftime('%H:%M:%S')}")
            return True
        else:
            print(f"[ERROR] Telegram error: {resp.json()}")
            return False

    except requests.exceptions.ConnectionError:
        print("[ERROR] Tidak ada koneksi internet.")
        return False
    except requests.exceptions.Timeout:
        print("[ERROR] Timeout — Telegram tidak merespons.")
        return False
    except Exception as e:
        print(f"[ERROR] {e}")
        return False


def cek_koneksi() -> bool:
    try:
        resp = requests.get(f"{BASE_URL}/getMe", timeout=10)
        data = resp.json()
        if data.get("ok"):
            print(f"[OK] Bot terhubung: {data['result']['first_name']}")
            return True
        else:
            print(f"[ERROR] Token tidak valid: {data}")
            return False
    except Exception as e:
        print(f"[ERROR] Gagal cek koneksi: {e}")
        return False


def _load_model():
    with open(PKL_PATH, "rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict):
        model         = payload["model"]
        scaler        = payload.get("scaler")
        butuh_scaling = payload.get("butuh_scaling", False)
    else:
        model         = payload
        scaler        = None
        butuh_scaling = False

    return model, scaler, butuh_scaling


def deteksi_dan_kirim_alert(sinyal: dict) -> dict:
    fitur = ["frekuensi", "amplitudo", "pola_burst"]

    model, scaler, butuh_scaling = _load_model()

    df = pd.DataFrame([sinyal])

    if butuh_scaling and scaler:
        X = scaler.transform(df[fitur])
    else:
        X = df[fitur]

    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]

    hasil = {
        "terdeteksi" : bool(pred),
        "confidence" : round(float(prob[pred]) * 100, 1),
        "label"      : "DRONE" if pred else "AMAN",
        "frekuensi"  : sinyal["frekuensi"],
        "amplitudo"  : sinyal["amplitudo"],
        "pola_burst" : sinyal["pola_burst"],
        "timestamp"  : datetime.now().isoformat()
    }

    if hasil["terdeteksi"]:
        kirim_alert(hasil)
    else:
        print(f"[SCAN] Aman — confidence: {hasil['confidence']:.1f}%")

    return hasil


def mulai_monitoring(interval_detik: int = 5, durasi_menit: int = 1):
    print(f"\n[MONITOR] Mulai monitoring ({durasi_menit} menit)...")
    kirim_status(
        f"🟢 *Sistem aktif*\n"
        f"Monitoring dimulai: `{datetime.now().strftime('%H:%M:%S')}`"
    )

    total      = 0
    terdeteksi = 0
    akhir      = time.time() + (durasi_menit * 60)

    while time.time() < akhir:
        sinyal = {
            "frekuensi" : float(np.random.normal(2450, 100)),
            "amplitudo" : float(np.clip(np.random.normal(0.6, 0.2), 0, 1)),
            "pola_burst": int(np.random.choice([0, 1]))
        }

        try:
            hasil = deteksi_dan_kirim_alert(sinyal)
            total += 1
            if hasil["terdeteksi"]:
                terdeteksi += 1
        except Exception as e:
            print(f"[ERROR] {e}")

        time.sleep(interval_detik)

    kirim_laporan_harian(total, terdeteksi)
    print(f"\n[SELESAI] Total scan: {total}, Drone terdeteksi: {terdeteksi}")


if __name__ == "__main__":
    print("=" * 40)
    print("  Drone Detection — Alert System")
    print("=" * 40)

    print("\n[1] Cek koneksi Telegram...")
    if not cek_koneksi():
        print("\nIsi TELEGRAM_TOKEN dan CHAT_ID dulu di bagian atas file!")
        exit(1)

    print("\n[2] Kirim pesan test...")
    kirim_status("✅ *Sistem terhubung!*\nDrone Detection Alert siap digunakan.")

    print("\n[3] Test deteksi sinyal drone...")
    sinyal_test = {
        "frekuensi" : 2450.0,
        "amplitudo" : 0.82,
        "pola_burst": 1
    }
    try:
        hasil = deteksi_dan_kirim_alert(sinyal_test)
        print(f"    Hasil: {hasil['label']} ({hasil['confidence']}%)")
    except FileNotFoundError:
        print("    model_drone.pkl tidak ditemukan — jalankan detector.py dulu")

    print("\n[4] Mau mulai monitoring 1 menit? (y/n): ", end="")
    jawab = input().strip().lower()
    if jawab == "y":
        mulai_monitoring(interval_detik=5, durasi_menit=1)

    print("\n[DONE] Alert system siap digunakan!")
