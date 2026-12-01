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
    """Ubah format metadata.json (kunci Inggris) ke kunci yang dibaca app.py."""
    m = dict(raw)
    ev = m.get("evaluation", {}) or {}
    inp = m.get("input_spec", {}) or {}

    # Algoritma & arsitektur CNN
    if "algoritma" not in m:
        arch_disp = m.get("architecture_display") or m.get("architecture") or "CNN"
        m["algoritma"] = f"CNN ({arch_disp})"

    # Strategi pelatihan / ekstraksi fitur otomatis CNN
    if "versi_pipeline" not in m:
        m["versi_pipeline"] = m.get("training_strategy", "Transfer Learning CNN")

    # Spesifikasi input citra
    if "urutan_kanal" not in m:
        sz = inp.get("image_size", 224)
        cs = inp.get("color_space", "RGB")
        m["urutan_kanal"] = f"{sz}×{sz} {cs}"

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
