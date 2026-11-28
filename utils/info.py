import json
from pathlib import Path

METADATA_PATH = Path(__file__).resolve().parent.parent / "models" / "metadata.json"

# Nama kelas di dataset (Inggris) -> nama yang ditampilkan di aplikasi (Indonesia)
NAMA_KELAS = {
    "black": "hitam",
    "blue": "biru",
    "brown": "coklat",
    "green": "hijau",
    "grey": "abu-abu",
    "gray": "abu-abu",
    "orange": "oranye",
    "pink": "pink",
    "purple": "ungu",
    "red": "merah",
    "white": "putih",
    "yellow": "kuning",
}


def terjemah_kelas(nama):
    """'black' -> 'hitam'. Nama yang tidak dikenal dikembalikan apa adanya."""
    return NAMA_KELAS.get(str(nama).strip().lower(), str(nama))


def _normalisasi(raw):
    """Ubah format metadata.json (nama kunci Inggris) ke kunci yang dibaca app.py."""
    m = dict(raw)
    ev = m.get("evaluation", {}) or {}
    fe = m.get("feature_extraction", {}) or {}

    # Algoritma
    tipe = str(m.get("model_type", "")).lower()
    if "algoritma" not in m:
        m["algoritma"] = "SVM" if "support vector" in tipe else m.get("model_type", "-")

    # Ekstraksi fitur (ditampilkan pada kartu kedua)
    if "versi_pipeline" not in m:
        metode = fe.get("method")
        k = fe.get("n_clusters")
        m["versi_pipeline"] = f"{metode} k={k}" if metode and k else "-"

    # Urutan kanal warna
    if "urutan_kanal" not in m:
        kanal = fe.get("channel_order")
        m["urutan_kanal"] = "".join(kanal) if kanal else fe.get("color_space", "RGB")

    # Metrik evaluasi
    m.setdefault("akurasi_test", ev.get("accuracy"))
    m.setdefault("f1_macro", ev.get("f1_macro", "-"))
    m.setdefault("f1_weighted", ev.get("f1_weighted", "-"))

    # Daftar kelas (diterjemahkan ke Indonesia agar warna swatch cocok)
    kelas = m.get("kelas") or m.get("classes") or []
    m["kelas"] = [terjemah_kelas(k) for k in kelas]
    return m


def muat_metadata():
    """Return dict metadata, atau None kalau file belum ada / rusak."""
    try:
        with open(METADATA_PATH, encoding="utf-8") as f:
            return _normalisasi(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        return None