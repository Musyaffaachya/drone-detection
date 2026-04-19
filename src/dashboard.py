# dashboard.py — versi dengan Telegram terintegrasi
# Jalankan: python src/dashboard.py
# Buka browser: http://localhost:5000

from flask import Flask, render_template, jsonify
import pickle
import pandas as pd
import numpy as np
import random
from datetime import datetime
from collections import deque
import threading
import time
import requests

app = Flask(__name__, template_folder='../templates', static_folder='../static')

# ─────────────────────────────────────────
# KONFIGURASI TELEGRAM
# ─────────────────────────────────────────
TELEGRAM_TOKEN   = "8485593518:AAEqcnLIArsPTa_XfdAP4sGwRIeMTIhaJYs"
CHAT_ID          = "6844665957"
TELEGRAM_ENABLED = True  # ganti True setelah isi token di atas

# ─────────────────────────────────────────
# STATE GLOBAL
# ─────────────────────────────────────────
log_deteksi   = deque(maxlen=100)
stats         = {"total": 0, "drone": 0, "aman": 0}
monitoring_on = False

# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────

def load_model():
    try:
        with open("data/models/model_drone.pkl", "rb") as f:
            payload = pickle.load(f)
        # Jika pkl format baru (dict), ambil model-nya
        if isinstance(payload, dict):
            return payload["model"], payload.get("scaler"), payload.get("butuh_scaling", False)
        else:
            # Format lama — model langsung
            return payload, None, False
    except FileNotFoundError:
        print("[WARN] model_drone.pkl tidak ditemukan — pakai simulasi saja")
        return None, None, False

model, scaler, butuh_scaling = load_model()
# ─────────────────────────────────────────
# TELEGRAM
# ─────────────────────────────────────────
def kirim_telegram(hasil: dict):
    if not TELEGRAM_ENABLED:
        return
    conf = hasil["confidence"]
    if conf >= 90:
        level, ikon = "BAHAYA TINGGI", "🔴"
    elif conf >= 75:
        level, ikon = "WASPADA", "🟡"
    else:
        level, ikon = "PERHATIAN", "🟠"

    pesan = (
        f"{ikon} *DRONE TERDETEKSI — {level}*\n"
        f"{'─'*26}\n"
        f"🕐 Waktu     : `{hasil['waktu']}`\n"
        f"📊 Keyakinan : `{conf}%`\n"
        f"📡 Frekuensi : `{hasil['frekuensi']} MHz`\n"
        f"⚡ Amplitudo  : `{hasil['amplitudo']} V`\n"
        f"📶 Burst      : `{'Ya' if hasil['pola_burst'] else 'Tidak'}`\n"
        f"{'─'*26}\n"
        f"_Drone Detection Dashboard_"
    )
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        resp = requests.post(url, data={"chat_id": CHAT_ID, "text": pesan, "parse_mode": "Markdown"}, timeout=5)
        if resp.json().get("ok"):
            print(f"[TELEGRAM] Alert terkirim pukul {hasil['waktu']}")
        else:
            print(f"[TELEGRAM] Gagal: {resp.json()}")
    except Exception as e:
        print(f"[TELEGRAM] Error: {e}")

# ─────────────────────────────────────────
# PREDIKSI SINYAL
# ─────────────────────────────────────────
def prediksi_sinyal(sinyal: dict) -> dict:
    waktu = datetime.now().strftime("%H:%M:%S")

    if model:
        df = pd.DataFrame([sinyal])
        fitur = ["frekuensi", "amplitudo", "pola_burst"]
        
        # Normalisasi jika model butuh (SVM/KNN)
        if butuh_scaling and scaler:
            X = scaler.transform(df[fitur])
        else:
            X = df[fitur].values
            
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0]
        conf = round(float(prob[pred]) * 100, 1)
    else:
        pred = 1 if sinyal["frekuensi"] < 2500 and sinyal["amplitudo"] > 0.6 else 0
        conf = round(random.uniform(75, 97) if pred else random.uniform(85, 99), 1)

    hasil = {
        "waktu"      : waktu,
        "frekuensi"  : round(sinyal["frekuensi"], 1),
        "amplitudo"  : round(sinyal["amplitudo"], 3),
        "pola_burst" : sinyal["pola_burst"],
        "terdeteksi" : bool(pred),
        "confidence" : conf,
        "label"      : "DRONE" if pred else "AMAN"
    }

    if hasil["terdeteksi"]:
        kirim_telegram(hasil)

    return hasil
# ─────────────────────────────────────────
# MONITORING LOOP
# ─────────────────────────────────────────
def monitoring_loop():
    global monitoring_on, stats
    while monitoring_on:
        sinyal = {
            "frekuensi" : float(np.random.normal(2450, 120)),
            "amplitudo" : float(np.clip(np.random.normal(0.6, 0.2), 0, 1)),
            "pola_burst": int(np.random.choice([0, 1]))
        }
        hasil = prediksi_sinyal(sinyal)
        log_deteksi.appendleft(hasil)
        stats["total"] += 1
        if hasil["terdeteksi"]:
            stats["drone"] += 1
        else:
            stats["aman"] += 1
        time.sleep(2)

# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/stats")
def api_stats():
    persen = round(stats["drone"] / stats["total"] * 100, 1) if stats["total"] > 0 else 0
    return jsonify({**stats, "persen_drone": persen})

@app.route("/api/log")
def api_log():
    return jsonify(list(log_deteksi))

@app.route("/api/scan", methods=["POST"])
def api_scan():
    sinyal = {
        "frekuensi" : float(np.random.normal(2450, 120)),
        "amplitudo" : float(np.clip(np.random.normal(0.6, 0.2), 0, 1)),
        "pola_burst": int(np.random.choice([0, 1]))
    }
    hasil = prediksi_sinyal(sinyal)
    log_deteksi.appendleft(hasil)
    stats["total"] += 1
    if hasil["terdeteksi"]:
        stats["drone"] += 1
    else:
        stats["aman"] += 1
    return jsonify(hasil)

@app.route("/api/monitor/start", methods=["POST"])
def api_monitor_start():
    global monitoring_on
    if not monitoring_on:
        monitoring_on = True
        t = threading.Thread(target=monitoring_loop, daemon=True)
        t.start()
    return jsonify({"status": "running"})

@app.route("/api/monitor/stop", methods=["POST"])
def api_monitor_stop():
    global monitoring_on
    monitoring_on = False
    return jsonify({"status": "stopped"})

@app.route("/api/monitor/status")
def api_monitor_status():
    return jsonify({"running": monitoring_on})

@app.route("/api/reset", methods=["POST"])
def api_reset():
    global stats
    log_deteksi.clear()
    stats = {"total": 0, "drone": 0, "aman": 0}
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("=" * 45)
    print("  Drone Detection Dashboard")
    print(f"  Telegram: {'AKTIF' if TELEGRAM_ENABLED else 'nonaktif'}")
    print("  Buka: http://localhost:5000")
    print("=" * 45)
    app.run(debug=True, host="0.0.0.0", port=5000)
