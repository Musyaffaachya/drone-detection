# sdr_reader.py
# Membaca sinyal RF dari RTL-SDR Blog V4 dan mengubahnya
# menjadi dict fitur yang siap diumpankan ke model ML.
#
# MODE SIMULASI  : USE_SIMULATION = True  (tidak butuh hardware)
# MODE HARDWARE  : USE_SIMULATION = False (butuh RTL-SDR colok)
#
# Install saat RTL tiba:
#   sudo apt install librtlsdr-dev rtl-sdr
#   pip install pyrtlsdr

import time
import numpy as np
from datetime import datetime

# ──────────────────────────────────────────────
# KONFIGURASI — ubah sesuai kebutuhan
# ──────────────────────────────────────────────
USE_SIMULATION  = True       # ← ganti False saat RTL-SDR sudah tiba

CENTER_FREQ_HZ  = 2_450_000_000   # 2.45 GHz — tengah band drone 2.4 GHz
SAMPLE_RATE_HZ  = 2_048_000       # 2.048 MS/s — laju sampling standar RTL-SDR
GAIN            = 30              # gain penerima dalam dB (0-49.6)
NUM_SAMPLES     = 256 * 1024      # 262144 sample per pembacaan (~0.13 detik data)
BURST_THRESHOLD = 0.6             # amplitudo di atas nilai ini dianggap burst aktif


# ──────────────────────────────────────────────
# KELAS UTAMA SDRReader
# ──────────────────────────────────────────────
class SDRReader:
    """
    Antarmuka tunggal untuk membaca sinyal RF.

    Cara pakai:
        reader = SDRReader()
        reader.mulai()
        sinyal = reader.baca_sinyal()
        reader.berhenti()

    Output baca_sinyal():
        {
          'frekuensi'  : float  — frekuensi dominan dalam MHz
          'amplitudo'  : float  — kekuatan sinyal rata-rata (0.0–1.0)
          'pola_burst' : int    — 1 jika ada pola burst khas drone, 0 jika tidak
          'waktu'      : str    — timestamp pembacaan
          'mode'       : str    — 'hardware' atau 'simulasi'
        }
    """

    def __init__(self,
                 frekuensi_mhz: float = CENTER_FREQ_HZ / 1e6,
                 simulasi: bool = USE_SIMULATION):
        self.frekuensi_hz  = int(frekuensi_mhz * 1e6)
        self.simulasi      = simulasi
        self._sdr          = None
        self._aktif        = False

    # ── Mulai koneksi ──────────────────────────
    def mulai(self):
        """Buka koneksi ke RTL-SDR atau aktifkan mode simulasi."""
        if self.simulasi:
            print("[SDR] Mode simulasi aktif (tidak butuh hardware)")
            self._aktif = True
            return

        # Mode hardware — butuh pyrtlsdr dan RTL-SDR colok
        try:
            from rtlsdr import RtlSdr
            self._sdr             = RtlSdr()
            self._sdr.center_freq = self.frekuensi_hz
            self._sdr.sample_rate = SAMPLE_RATE_HZ
            self._sdr.gain        = GAIN
            self._aktif           = True
            print(f"[SDR] Hardware terhubung — frekuensi: {self.frekuensi_hz/1e6:.1f} MHz")
        except ImportError:
            print("[SDR] pyrtlsdr belum terinstall → fallback ke simulasi")
            print("      Install: pip install pyrtlsdr")
            self.simulasi = True
            self._aktif   = True
        except Exception as e:
            print(f"[SDR] RTL-SDR tidak terdeteksi: {e}")
            print("      Pastikan RTL-SDR sudah colok dan driver sudah di-blacklist")
            print("      Fallback ke mode simulasi")
            self.simulasi = True
            self._aktif   = True

    # ── Baca satu sampel sinyal ────────────────
    def baca_sinyal(self) -> dict:
        """
        Baca satu window sinyal dan ekstrak fitur.
        Return dict yang formatnya identik dengan output data_generator.py.
        """
        if not self._aktif:
            raise RuntimeError("Panggil mulai() terlebih dahulu")

        if self.simulasi:
            return self._sinyal_simulasi()
        else:
            return self._sinyal_hardware()

    # ── Berhenti ──────────────────────────────
    def berhenti(self):
        """Tutup koneksi RTL-SDR dengan bersih."""
        if self._sdr is not None:
            try:
                self._sdr.close()
            except Exception:
                pass
        self._aktif = False
        print("[SDR] Koneksi ditutup")

    # ── Mode hardware ──────────────────────────
    def _sinyal_hardware(self) -> dict:
        """
        Baca sample IQ dari RTL-SDR lalu ekstrak fitur:
        1. Amplitudo rata-rata dari magnitude IQ
        2. Frekuensi dominan dari FFT
        3. Pola burst dari analisis energi temporal
        """
        samples = self._sdr.read_samples(NUM_SAMPLES)
        return ekstrak_fitur(
            samples,
            center_freq_hz=self.frekuensi_hz,
            sample_rate_hz=SAMPLE_RATE_HZ,
            mode="hardware"
        )

    # ── Mode simulasi ──────────────────────────
    def _sinyal_simulasi(self) -> dict:
        """
        Bangkitkan sinyal simulasi realistis tanpa hardware.
        Distribusi sama dengan data_generator.py versi realistis.
        """
        # 30% kemungkinan simulasikan sinyal drone
        is_drone = np.random.random() < 0.30

        if is_drone:
            frekuensi  = float(np.random.normal(2450, 80))
            amplitudo  = float(np.clip(np.random.normal(0.75, 0.12), 0, 1))
            pola_burst = int(np.random.choice([1, 0], p=[0.70, 0.30]))
        else:
            frekuensi  = float(np.random.uniform(2300, 5900))
            amplitudo  = float(np.clip(np.random.normal(0.35, 0.18), 0, 1))
            pola_burst = int(np.random.choice([1, 0], p=[0.25, 0.75]))

        return {
            "frekuensi"  : round(frekuensi, 2),
            "amplitudo"  : round(amplitudo, 4),
            "pola_burst" : pola_burst,
            "waktu"      : datetime.now().strftime("%H:%M:%S"),
            "mode"       : "simulasi"
        }


# ──────────────────────────────────────────────
# FUNGSI EKSTRAKSI FITUR (untuk mode hardware)
# ──────────────────────────────────────────────
def ekstrak_fitur(samples: np.ndarray,
                  center_freq_hz: int,
                  sample_rate_hz: int,
                  mode: str = "hardware") -> dict:
    """
    Ubah array sample IQ mentah menjadi dict fitur.

    Parameter:
        samples        : array kompleks IQ dari RTL-SDR
        center_freq_hz : frekuensi tengah tuning (Hz)
        sample_rate_hz : laju sampling (Hz)
        mode           : label untuk logging

    Proses:
        1. Hitung amplitudo = |I + jQ| dirata-rata
        2. FFT → temukan frekuensi dominan
        3. Analisis energi temporal → deteksi pola burst
    """
    # ── 1. Amplitudo ──────────────────────────
    magnitude = np.abs(samples)
    amplitudo = float(np.clip(magnitude.mean(), 0, 1))

    # ── 2. Frekuensi dominan via FFT ──────────
    fft_hasil  = np.abs(np.fft.fft(samples))
    fft_freq   = np.fft.fftfreq(len(samples), d=1.0/sample_rate_hz)

    # Cari indeks frekuensi dengan energi tertinggi
    idx_dominan   = np.argmax(fft_hasil)
    offset_hz     = fft_freq[idx_dominan]
    frekuensi_mhz = (center_freq_hz + offset_hz) / 1e6

    # ── 3. Deteksi pola burst ─────────────────
    # Bagi sinyal menjadi 16 segmen, hitung energi tiap segmen
    # Drone: ada segmen yang sangat aktif (burst) diselingi tenang
    # Noise: energi merata di semua segmen
    n_segmen  = 16
    panjang   = len(magnitude) // n_segmen
    segmen    = [magnitude[i*panjang:(i+1)*panjang].mean()
                 for i in range(n_segmen)]
    segmen_np = np.array(segmen)

    # Pola burst terdeteksi jika ada segmen di atas threshold
    # DAN ada variasi energi yang signifikan antar segmen
    ada_burst       = bool(segmen_np.max() > BURST_THRESHOLD)
    variasi_tinggi  = bool(segmen_np.std() > 0.05)
    pola_burst      = int(ada_burst and variasi_tinggi)

    return {
        "frekuensi"  : round(float(frekuensi_mhz), 2),
        "amplitudo"  : round(amplitudo, 4),
        "pola_burst" : pola_burst,
        "waktu"      : datetime.now().strftime("%H:%M:%S"),
        "mode"       : mode
    }


# ──────────────────────────────────────────────
# FUNGSI HELPER — untuk integrasi cepat
# ──────────────────────────────────────────────
def baca_sinyal_sekali(frekuensi_mhz: float = 2450.0) -> dict:
    """
    Baca satu sinyal lalu tutup koneksi.
    Berguna untuk testing cepat dari terminal atau script lain.
    """
    reader = SDRReader(frekuensi_mhz=frekuensi_mhz)
    reader.mulai()
    sinyal = reader.baca_sinyal()
    reader.berhenti()
    return sinyal


def monitoring_loop(frekuensi_mhz: float = 2450.0,
                    interval_detik: float = 2.0,
                    durasi_menit: float = 1.0,
                    callback=None):
    """
    Loop monitoring berkelanjutan.
    Memanggil callback(sinyal) setiap interval_detik.
    Jika callback=None, cetak sinyal ke terminal.

    Contoh pakai di main.py:
        from sdr_reader import monitoring_loop
        from detector   import prediksi
        from alert      import kirim_alert

        def handle(sinyal):
            hasil = prediksi(sinyal)
            if hasil['terdeteksi']:
                kirim_alert(hasil)

        monitoring_loop(callback=handle, durasi_menit=60)
    """
    reader = SDRReader(frekuensi_mhz=frekuensi_mhz)
    reader.mulai()

    batas_waktu = time.time() + (durasi_menit * 60)
    jumlah_baca = 0

    print(f"\n[MONITOR] Mulai — interval {interval_detik}s, "
          f"durasi {durasi_menit} menit")
    print(f"          Tekan Ctrl+C untuk berhenti\n")

    try:
        while time.time() < batas_waktu:
            sinyal   = reader.baca_sinyal()
            jumlah_baca += 1

            if callback:
                callback(sinyal)
            else:
                # Default: cetak ke terminal
                mode = sinyal.get("mode", "?")
                print(
                    f"[{sinyal['waktu']}] "
                    f"Freq: {sinyal['frekuensi']:7.1f} MHz | "
                    f"Amp: {sinyal['amplitudo']:.3f} | "
                    f"Burst: {sinyal['pola_burst']} | "
                    f"[{mode}]"
                )

            time.sleep(interval_detik)

    except KeyboardInterrupt:
        print("\n[MONITOR] Dihentikan oleh pengguna")
    finally:
        reader.berhenti()
        print(f"[MONITOR] Total pembacaan: {jumlah_baca}")


# ──────────────────────────────────────────────
# JALANKAN LANGSUNG UNTUK TEST
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  SDR Reader — Test Mode")
    print("=" * 50)
    print(f"  Simulasi     : {USE_SIMULATION}")
    print(f"  Frekuensi    : {CENTER_FREQ_HZ/1e6:.1f} MHz")
    print(f"  Sample rate  : {SAMPLE_RATE_HZ/1e6:.3f} MS/s")
    print()

    # Test 1: baca satu sinyal
    print("[TEST 1] Baca satu sinyal:")
    sinyal = baca_sinyal_sekali()
    for k, v in sinyal.items():
        print(f"         {k:12}: {v}")

    # Test 2: integrasi dengan detector (jika model ada)
    print("\n[TEST 2] Integrasi dengan detector:")
    try:
        from detector import prediksi
        hasil = prediksi(sinyal)
        print(f"         Label      : {hasil['label']}")
        print(f"         Confidence : {hasil['confidence']}%")
        print(f"         Model      : {hasil['model']}")
    except FileNotFoundError:
        print("         model_drone.pkl belum ada — jalankan detector.py dulu")
    except Exception as e:
        print(f"         Error: {e}")

    # Test 3: monitoring 10 detik
    print("\n[TEST 3] Monitoring 10 detik (Ctrl+C untuk skip):")
    monitoring_loop(
        frekuensi_mhz=2450.0,
        interval_detik=2.0,
        durasi_menit=10/60   # 10 detik
    )

    print("\n[SELESAI] sdr_reader.py siap digunakan.")
    print("          Ganti USE_SIMULATION = False saat RTL-SDR sudah tiba.")
