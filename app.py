import time
from html import escape
from collections import Counter, deque

import numpy as np
import streamlit as st
import av
import cv2
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from utils.info import muat_metadata
from utils.prediction import predict_color
from utils.preprocessing import load_image_rgb_safe
from utils.roi import kotak_tengah, area_objek_otomatis

st.set_page_config(
    page_title="Color Detection",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Warna untuk keperluan tampilan saja (bukan bagian model)
# ---------------------------------------------------------------------------
WARNA_HEX = {
    "merah": "#D7263D",
    "oranye": "#F57F17",
    "kuning": "#F9C80E",
    "hijau": "#2E9E5B",
    "biru": "#2B59C3",
    "ungu": "#7B3FA0",
    "pink": "#F06FA6",
    "coklat": "#7A4B2A",
    "hitam": "#16161A",
    "putih": "#F4F4F0",
    "abu-abu": "#8A9099",
}


def hex_kelas(nama):
    return WARNA_HEX.get(str(nama).strip().lower(), "#C9CED6")


def teks_kontras(r, g, b):
    """Putih atau hitam, mana yang lebih terbaca di atas warna (r, g, b)."""
    return "#14151A" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#FFFFFF"


# Data anggota tim (dipakai di halaman Tentang)
ANGGOTA = [
    (1, "Tengku Nurhafizhah", "Dataset dan EDA", "#F0287F",
     "Menyiapkan dataset 11 kelas warna, memeriksa kualitas data, dan membagi data latih, validasi, dan uji."),
    (2, "Gadiza Nabila Ramadhan", "Preprocessing & Augmentasi", "#14B8A6",
     "Menyiapkan pipeline preprocessing citra RGB, normalisasi standar ImageNet, dan augmentasi ramah-warna untuk input CNN."),
    (3, "Istiqomah", "Pemodelan Deep Learning CNN", "#F5A300",
     "Membangun, membandingkan, dan melakukan fine-tuning arsitektur CNN Transfer Learning, lalu mengevaluasinya dengan accuracy, macro F1, dan confusion matrix."),
    (4, "Nashwa Isnainiah Sonsana", "Aplikasi web", "#2D6BCF",
     "Membangun tampilan Streamlit, fitur unggah dan kamera, serta menghubungkannya dengan model."),
]


def kartu_tim():
    return "".join(
        f'''<div class="member"><div class="av" style="background:{warna}">{n}</div>
          <h4>{escape(nama)}</h4><div class="role">{escape(peran)}</div>
          <p>{escape(desk)}</p></div>'''
        for n, nama, peran, warna, desk in ANGGOTA
    )


# Ilustrasi orang tersenyum (SVG). Ganti dengan foto bila ada:
# taruh file di assets/ lalu pakai st.image di dalam kolom kanan hero.
ILUSTRASI = """
<svg viewBox="0 0 360 380" role="img" aria-label="Ilustrasi seseorang yang sedang tersenyum"
     xmlns="http://www.w3.org/2000/svg">
  <circle cx="180" cy="196" r="158" fill="#FFD23F"/>
  <circle cx="58" cy="72" r="20" fill="#FF6B9A"/>
  <circle cx="312" cy="58" r="14" fill="#2ED3B7"/>
  <circle cx="330" cy="236" r="22" fill="#FF8A3D"/>
  <circle cx="34" cy="262" r="13" fill="#8B5CF6"/>
  <circle cx="276" cy="338" r="11" fill="#FF6B9A"/>
  <path d="M46 380 C46 298 110 272 180 272 C250 272 314 298 314 380 Z" fill="#14B8A6"/>
  <path d="M146 272 Q180 306 214 272 Z" fill="#0F8F82"/>
  <rect x="158" y="236" width="44" height="52" rx="14" fill="#B97A4E"/>
  <circle cx="108" cy="196" r="15" fill="#D08F5F"/>
  <circle cx="252" cy="196" r="15" fill="#D08F5F"/>
  <ellipse cx="180" cy="188" rx="72" ry="80" fill="#DDA06C"/>
  <path d="M106 186 C96 102 148 74 192 78 C250 82 268 132 254 188
           C242 152 216 136 180 136 C144 136 118 152 106 186 Z" fill="#2B1B17"/>
  <path d="M148 192 q12 -13 24 0" stroke="#2B1B17" stroke-width="6" fill="none" stroke-linecap="round"/>
  <path d="M188 192 q12 -13 24 0" stroke="#2B1B17" stroke-width="6" fill="none" stroke-linecap="round"/>
  <circle cx="142" cy="218" r="12" fill="#FF6B9A" opacity=".45"/>
  <circle cx="218" cy="218" r="12" fill="#FF6B9A" opacity=".45"/>
  <path d="M148 214 Q180 262 212 214 Z" fill="#7A2230"/>
  <path d="M155 216 Q180 232 205 216 Z" fill="#fff"/>
</svg>
"""

# ---------------------------------------------------------------------------
# Gaya (dioptimalkan untuk layar 16:10 MacBook 13")
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500..800&family=Figtree:wght@400;500;600;700&display=swap');

    /*
      Palet utama (ubah di sini saja):
      --ink        warna teks dan judul (ganti ke #1F5FBF kalau mau biru lebih cerah)
      --accent     kata "warna" di judul
      --btn        warna KEDUA tombol (unggah dan kamera)
    */
    :root {
        --ink: #172447;
        --muted: #596986;
        --line: #E1E9F7;
        --accent: #FF2E93;
        --btn: #F0287F;
        --btn-hover: #D91E70;
        --btn-text: #FFFFFF;
    }
    html, body, [class*="css"] { font-family: 'Figtree', sans-serif; color: var(--ink); }
    .stApp, [data-testid="stAppViewContainer"] {
        min-height: 100vh;
        background:
            radial-gradient(ellipse at 94% 24%, rgba(199, 218, 255, .76), transparent 36%),  /* biru kanan atas */
            radial-gradient(ellipse at 7% 94%,  rgba(213, 230, 255, .70), transparent 36%),  /* biru kiri bawah */
            radial-gradient(ellipse at 98% 96%, rgba(255, 190, 130, .55), transparent 30%),  /* oranye kanan bawah */
            radial-gradient(ellipse at 2% 4%,   rgba(255, 205, 160, .40), transparent 26%),  /* oranye kiri atas */
            #FFFFFF !important;                                                              /* dasar putih */
    }
    [data-testid="stHeader"] { display: none; }
    [data-testid="stSidebar"], [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] { display: none; }
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 1340px;
        padding: .8rem 2.8rem 1.8rem !important;
    }
    h1, h2, h3 { font-family: 'Bricolage Grotesque', sans-serif; letter-spacing: -.03em; }
    h3 { font-size: 1.45rem !important; }

    /* ---------- Header ---------- */
    .site-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        max-width: 1340px;
        margin: 0 auto;
        padding: .9rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, .75);
    }
    .site-brand {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: var(--ink);
        text-decoration: none !important;
        white-space: nowrap;
    }
    .site-brand strong { font: 800 1.2rem 'Bricolage Grotesque', sans-serif; }
    .brand-symbol { position: relative; width: 40px; height: 32px; }
    .brand-symbol i { position: absolute; width: 21px; height: 21px; border-radius: 50%; background: #75A3F2; }
    .brand-symbol i:nth-child(1) { left: 1px; top: 5px; background: #A8C6F8; }
    .brand-symbol i:nth-child(2) { left: 9px; top: 0; background: #77A4F1; }
    .brand-symbol i:nth-child(3) { left: 16px; top: 8px; background: #2457B8; }
    .site-nav { display: flex; align-items: center; gap: .8rem; }
    .site-nav a {
        padding: .58rem 1rem;
        border-radius: 999px;
        color: var(--ink);
        font-weight: 600;
        text-decoration: none !important;
        transition: background .16s ease, color .16s ease;
    }
    .site-nav a.active { background: var(--btn); color: #fff; }
    .site-nav a:hover { background: var(--btn); color: #fff; }

    /* ---------- Informasi dan aksi utama (dioptimalkan untuk layar 16:10 MacBook Pro M1 13") ---------- */
    .hero2 {
        container-type: inline-size;
        position: relative;          /* acuan posisi untuk ilustrasi orang */
        display: block;
        min-height: clamp(540px, calc(100vh - 185px), 660px);
        padding: 0;
        color: var(--ink);
    }
    /* Lebar blok teks mengikuti baris judul terpanjang; paragraf dikunci sama lebar */
    .hero2 .h-text { width: fit-content; max-width: 100%; padding-top: 3.8rem; }
    .hero2 h1 {
        margin: 0 !important;
        padding: 0;
        font: 800 clamp(2.9rem, 7.6cqw, 4.6rem)/1.03 'Bricolage Grotesque', sans-serif;
        letter-spacing: -.045em;
        color: var(--ink);
        white-space: nowrap;
    }
    .hero2 h1 .accent { color: var(--accent); }
    .hero2 p {
        width: 0;
        min-width: 100%;
        margin: 1.8rem 0 0;          /* jarak ke judul: makin besar makin turun */
        font-size: .92rem;           /* ukuran paragraf lebih proporsional di 1440x900 */
        line-height: 1.75;
        color: #4F5F7B;
        text-align: justify;
        text-justify: inter-word;
    }
    .pelangi { width: 5.8rem; height: 5px; margin-top: 1.5rem; border-radius: 99px; background: #2F5BFF; }
    /* Orang "duduk" di atas kotak "Tentang sistem ini" */
    .hero2 .h-art {
        position: absolute;
        right: -2.4rem;              /* makin negatif, makin ke kanan */
        bottom: -0.9rem;             /* makin negatif, makin turun */
        width: min(360px, 44cqw);
        z-index: 2;
    }
    .hero2 svg { display: block; width: 100%; height: auto; }
    .st-key-action-panel {
        padding: 4.2rem 0 0;
        border: 0;
        background: transparent;
        box-shadow: none;
    }
    .action-heading { margin: 0 0 1.4rem; }
    .action-heading span {
        color: #5273AF;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .action-heading h2 {
        margin: .35rem 0 .4rem;
        color: var(--ink);
        font: 800 1.95rem/1.1 'Bricolage Grotesque', sans-serif;
        letter-spacing: -.03em;
    }
    .action-heading p { margin: 0; color: #596986; line-height: 1.5; }
    .st-key-action-panel [data-testid="stCaptionContainer"] p { color: #4F5F7B; }

    /* Dua tombol utama: ukuran dan warna SAMA */
    .st-key-btn_kamera button,
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"] {
        height: 4.9rem;
        min-height: 4.9rem;
        border: 0;
        border-radius: 15px;
        background: var(--btn);
        color: var(--btn-text);
        box-shadow: none;
        transition: transform .12s ease, box-shadow .12s ease, background .12s ease;
    }
    .st-key-btn_kamera > div { display: flex; justify-content: center; }
    .st-key-btn_kamera button {
        position: relative;
        width: min(100%, 30rem);
        margin: 0;
        justify-content: center;
    }
    .st-key-btn_kamera button > div { width: auto; justify-content: center; }
    .st-key-btn_kamera button p {
        width: auto;
        margin: 0;
        padding: 0;
        text-align: center;
        font: 700 1rem 'Bricolage Grotesque', sans-serif;
        letter-spacing: -.02em;
        color: var(--btn-text);
    }
    /* Kotak unggah dibuat tampil sebagai tombol besar; klik langsung membuka pemilih file */
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"] {
        position: relative;
        display: flex;
        width: min(100%, 30rem);
        margin: 0 auto;
        align-items: center;
        justify-content: center;
        padding: 0;
        cursor: pointer;
    }
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"]::before {
        content: "Unggah gambar";
        font: 700 1rem 'Bricolage Grotesque', sans-serif;
        letter-spacing: -.02em;
        color: var(--btn-text);
    }
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"] button {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        opacity: 0;
        cursor: pointer;
    }
    /* Tombol silang (hapus gambar): bulat putih di ujung kanan tombol unggah */
    .st-key-up_wrap { position: relative; }
    .st-key-hapus_file {
        position: absolute;
        top: 2.45rem;
        right: max(.9rem, calc(50% - 15rem + .9rem));
        transform: translateY(-50%);
        width: auto !important;
        z-index: 10;
    }
    .st-key-hapus_file button {
        width: 2.2rem;
        min-width: 2.2rem;
        height: 2.2rem;
        min-height: 2.2rem;
        padding: 0;
        border: 0;
        border-radius: 50%;
        background: #fff;
        color: var(--btn);
        box-shadow: 0 2px 8px rgba(0, 0, 0, .2);
    }
    .st-key-hapus_file button p { margin: 0; font-size: 1.05rem; font-weight: 800; line-height: 1; }
    .st-key-hapus_file button:hover { background: #FFE3EF; color: var(--btn-hover); }
    .st-key-btn_kamera button:hover,
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"]:hover {
        transform: translateY(-3px);
        background: var(--btn-hover);
        box-shadow: 0 8px 20px rgba(240, 40, 127, .28);
        color: var(--btn-text);
    }
    .st-key-btn_kamera button:hover p { color: var(--btn-text); }
    .st-key-btn_kamera button:active,
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"]:active {
        transform: translateY(2px);
    }
    [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"]:focus-within {
        outline: 3px solid #2F5BFF;
        outline-offset: 3px;
    }
    button:focus-visible, [data-baseweb="tab"]:focus-visible {
        outline: 4px solid #14151A !important;
        outline-offset: 3px !important;
    }
    @media (prefers-reduced-motion: reduce) {
        .st-key-btn_kamera button,
        [class*="st-key-up_file"] [data-testid="stFileUploaderDropzone"] { transition: none; }
    }

    /* ---------- Area kerja ---------- */
    .kerja-judul { display: flex; align-items: center; gap: .6rem; margin: 2.4rem 0 .8rem; }
    .kerja-judul b {
        padding: .25rem .8rem;
        border-radius: 99px;
        background: var(--ink);
        color: #fff;
        font-size: .9rem;
    }
    [data-testid="stImage"] img { border-radius: 20px; }
    video { border-radius: 20px; }

    /* ---------- Kartu hasil ---------- */
    .swatch-card {
        overflow: hidden;
        border-radius: 24px;
        background: #fff;
        box-shadow: 0 30px 50px -26px var(--glow), 0 0 0 1px rgba(0,0,0,.06);
    }
    .sw-top {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 200px;
        padding: 1.3rem 1.5rem 1.2rem;
    }
    .sw-tag { font-size: 1rem; font-weight: 700; }
    .sw-name {
        margin: 0;
        font: 800 clamp(2.6rem, 5vw, 3.8rem)/1 'Bricolage Grotesque', sans-serif;
        letter-spacing: -.04em;
        overflow-wrap: anywhere;
        text-transform: capitalize;
    }
    .sw-body { padding: .25rem 1.5rem .9rem; }
    .sw-row {
        display: flex;
        justify-content: space-between;
        padding: .65rem 0;
        border-bottom: 1px solid var(--line);
        color: var(--muted);
        font-size: 1.02rem;
    }
    .sw-row strong { color: var(--ink); font-variant-numeric: tabular-nums; }
    .sw-bar { height: 10px; margin-top: .9rem; border-radius: 99px; background: #ECEAF4; overflow: hidden; }
    .sw-bar i { display: block; height: 100%; border-radius: 99px; background: var(--ink); }
    .sw-note { margin: .45rem 0 0; color: var(--muted); font-size: .88rem; }

    /* ---------- Panduan kamera ---------- */
    .steps { margin: .4rem 0 0; padding: 0; list-style: none; counter-reset: s; }
    .steps li {
        position: relative;
        padding: 0 0 1.1rem 2.7rem;
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.55;
        counter-increment: s;
    }
    .steps li:before {
        content: counter(s);
        position: absolute; left: 0; top: -2px;
        display: grid; place-items: center;
        width: 1.9rem; height: 1.9rem;
        border-radius: 50%;
        background: var(--btn); color: #fff;
        font: 700 .95rem 'Figtree', sans-serif;
    }
    .steps b { color: var(--ink); }

    /* ---------- Tentang kami (latar belakang dan tim) ---------- */
    .about { margin: 3.2rem 0 1.2rem; scroll-margin-top: 1rem; }
    .about-label {
        color: #5273AF; font-size: .72rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase;
    }
    .about h2 {
        margin: .4rem 0 .8rem;
        font: 800 clamp(1.7rem, 3vw, 2.3rem)/1.1 'Bricolage Grotesque', sans-serif;
        letter-spacing: -.03em; color: var(--ink);
    }
    .about p {
        max-width: none;             /* penuh selebar halaman */
        margin: 0 0 1rem;
        color: #4F5F7B;
        font-size: 1.05rem;
        line-height: 1.8;
        text-align: justify;         /* rata kiri-kanan */
        text-justify: inter-word;
    }
    .about-goals { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 1.2rem 0 2rem; }
    .about-goal {
        padding: 1rem 1.1rem; border-radius: 18px;
        background: rgba(255,255,255,.85); border: 1px solid #FFE0C7;
    }
    .about-goal b { display: block; margin-bottom: .25rem; color: var(--ink); }
    .about-goal span { color: #596986; font-size: .92rem; line-height: 1.55; }
    .team { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-top: .8rem; }
    .member {
        padding: 1.2rem 1.1rem; border-radius: 20px; background: #fff;
        box-shadow: 0 0 0 1px rgba(0,0,0,.06), 0 18px 30px -22px rgba(23,36,71,.35);
    }
    .member .av {
        display: grid; place-items: center; width: 52px; height: 52px; margin-bottom: .8rem;
        border-radius: 50%; color: #fff; font: 800 1.2rem 'Bricolage Grotesque', sans-serif;
    }
    .member h4 { margin: 0; font: 700 1.02rem 'Figtree', sans-serif; color: var(--ink); }
    .member .role { margin: .15rem 0 .5rem; color: var(--accent); font-weight: 600; font-size: .86rem; }
    .member p { margin: 0; color: #596986; font-size: .88rem; line-height: 1.55; }

    /* ---------- Tentang sistem ---------- */
    [data-testid="stExpander"] {
        position: relative;
        z-index: 1;
        margin-top: .75rem;
        border: 1px solid #FFE0C7;
        border-radius: 22px;
        background: #fff;
        color: #fff;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stExpander"] .doc h3,
    [data-testid="stExpander"] .doc b { color: var(--ink); }
    [data-testid="stExpander"] .doc ul,
    [data-testid="stExpander"] .stCaption { color: var(--muted); }
    .steps b { color: var(--ink); }
    .swatch-card { --muted: #4F5562; }
    [data-testid="stMetric"] { padding: .8rem 1rem; background: #FFF4EA; border-radius: 14px; }
    /* Nilai metrik panjang tidak dipotong "...", boleh turun baris */
    [data-testid="stMetricValue"] { font-size: 1.55rem !important; line-height: 1.25 !important; }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }
    .kelas-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(112px, 1fr));
        gap: 10px;
        margin: .6rem 0 1.4rem;
    }
    .kelas { overflow: hidden; border-radius: 14px; background: #fff; box-shadow: 0 0 0 1px rgba(0,0,0,.08); }
    .kelas i { display: block; height: 56px; background: var(--c); }
    .kelas span { display: block; padding: .5rem .7rem; font-weight: 600; font-size: .92rem; }
    .doc h3 { margin: 0 0 .5rem; }
    .doc ul { margin: 0; padding-left: 1.1rem; color: var(--muted); line-height: 1.7; }
    .doc li { margin-bottom: .35rem; }
    .doc b { color: var(--ink); }
    [data-testid="stAlert"] { border-radius: 14px; }

    @media (max-width: 1100px) {
        .st-key-hasil-layout [data-testid="stHorizontalBlock"] {
            display: grid;
            grid-template-columns: minmax(0, 1fr);
            gap: 1rem;
        }
        .st-key-hasil-layout [data-testid="stColumn"] {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            flex: none !important;
        }
    }

    @media (max-width: 760px) {
        .block-container, [data-testid="stMainBlockContainer"] { padding: .4rem 1rem 3rem !important; }
        .st-key-landing-layout [data-testid="stHorizontalBlock"] {
            display: grid;
            grid-template-columns: minmax(0, 1fr);
            gap: 1.5rem;
        }
        .st-key-landing-layout [data-testid="stColumn"] {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            flex: none !important;
        }
        .sw-top { min-height: 210px; }
    }
    /* Layar sempit: orang kembali di bawah teks (tidak menimpa) */
    @media (max-width: 1100px) {
        .hero2 { display: flex; flex-direction: column; align-items: flex-start; min-height: 0; }
        .hero2 .h-text { padding-top: 1.6rem; }
        .st-key-action-panel { padding-top: 1.6rem; }
        .hero2 .h-art {
            position: static;
            align-self: center;
            width: min(220px, 65%);
            margin-top: 1.5rem;
        }
    }
    @media (max-width: 760px) {
        .st-key-action-panel { padding-top: 0; }
        .site-header { flex-wrap: wrap; padding: .7rem 1rem; }
        .site-nav { gap: .2rem; }
        .site-nav a { padding: .5rem .7rem; font-size: .88rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Komponen tampilan
# ---------------------------------------------------------------------------
def tampilkan_hasil(res):
    r, g, b = res["rgb"]
    hex_color = f"#{r:02X}{g:02X}{b:02X}"
    fg = teks_kontras(r, g, b)
    persen = max(0, min(100, round(res["confidence"] * 100)))
    st.markdown(
        f"""
        <div class="swatch-card" style="--glow:rgba({r},{g},{b},.55)">
          <div class="sw-top" style="background:rgb({r},{g},{b});color:{fg}">
            <span class="sw-tag">Warna benda ini adalah</span>
            <p class="sw-name">{escape(str(res['label']))}</p>
          </div>
          <div class="sw-body">
            <div class="sw-row"><span>RGB</span><strong>{r}, {g}, {b}</strong></div>
            <div class="sw-row"><span>HEX</span><strong>{hex_color}</strong></div>
            <div class="sw-row" style="border:0;padding-bottom:0">
              <span>Tingkat keyakinan</span><strong>{persen}%</strong>
            </div>
            <div class="sw-bar"><i style="width:{persen}%"></i></div>
            <p class="sw-note">Perkiraan untuk gambar ini, bukan akurasi model.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Kamera real-time
# ---------------------------------------------------------------------------
def _gambar_sudut(img, x1, y1, x2, y2, skala=1.0):
    """Empat sudut penanda area analisis (putih dengan bayangan gelap)."""
    n = max(18, int(28 * skala))
    t_luar = max(4, int(5 * skala))
    t_dalam = max(2, int(2.5 * skala))
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        for warna, tebal in (((0, 0, 0), t_luar), ((255, 255, 255), t_dalam)):
            cv2.line(img, (cx, cy), (cx + dx * n, cy), warna, tebal)
            cv2.line(img, (cx, cy), (cx, cy + dy * n), warna, tebal)


def _gambar_label(img, teks, x, y, bgr, fg_bgr, skala=1.0):
    """Label berlatar warna terdeteksi. (x, y) = pojok kiri atas label."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.65, 0.78 * skala)
    tebal_teks = max(2, int(round(2 * skala)))
    (tw, th), _ = cv2.getTextSize(teks, font, font_scale, tebal_teks)
    pad = max(8, int(10 * skala))
    x2, y2 = x + tw + 2 * pad, y + th + 2 * pad
    cv2.rectangle(img, (x, y), (x2, y2), bgr, -1)
    cv2.rectangle(img, (x, y), (x2, y2), (255, 255, 255), max(2, int(2 * skala)))
    cv2.putText(img, teks, (x + pad, y + pad + th), font, font_scale, fg_bgr, tebal_teks, cv2.LINE_AA)
    return y2


class ColorProcessor(VideoProcessorBase):
    def __init__(self):
        self.last_time = 0.0
        self.result = None
        self.interval = 0.25  # detik, ~4 prediksi per detik
        self.riwayat = deque(maxlen=5)  # 5 prediksi terakhir
        self.mirror = False

    def _stabilkan(self, hasil):
        """Voting label terbanyak dari beberapa prediksi terakhir."""
        self.riwayat.append(hasil)
        label = Counter(r["label"] for r in self.riwayat).most_common(1)[0][0]
        cocok = [r for r in self.riwayat if r["label"] == label]
        rgb = tuple(int(np.median([r["rgb"][c] for r in cocok])) for c in range(3))
        conf = float(np.mean([r["confidence"] for r in cocok]))
        return {"label": label, "rgb": rgb, "confidence": conf}

    def recv(self, frame):
        img_bgr = frame.to_ndarray(format="bgr24")
        if self.mirror:
            img_bgr = cv2.flip(img_bgr, 1)

        h, w = img_bgr.shape[:2]
        skala = w / 640.0
        x1, y1, x2, y2 = kotak_tengah(w, h)

        now = time.time()
        if now - self.last_time >= self.interval:
            self.last_time = now
            area = img_bgr[y1:y2, x1:x2]
            area_rgb = cv2.cvtColor(area, cv2.COLOR_BGR2RGB)
            area_rgb = cv2.resize(area_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            self.result = self._stabilkan(predict_color(area_rgb))

        # Redupkan ringan area di luar kotak (alpha=0.68 agar tetap jernih & tidak suram)
        out = cv2.convertScaleAbs(img_bgr, alpha=0.68)
        out[y1:y2, x1:x2] = img_bgr[y1:y2, x1:x2]
        _gambar_sudut(out, x1, y1, x2, y2, skala=skala)

        jarak = max(12, int(14 * skala))
        if self.result:
            r, g, b = self.result["rgb"]
            teks = f"{self.result['label']}  {self.result['confidence']:.0%}"
            fg = (20, 20, 20) if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else (255, 255, 255)
            ly = y2 + jarak if y2 + int(70 * skala) < h else y1 + jarak
            _gambar_label(out, teks, x1, ly, (b, g, r), fg, skala=skala)
        else:
            _gambar_label(out, "Arahkan objek ke kotak", x1, y2 + jarak, (255, 255, 255), (20, 20, 20), skala=skala)

        return av.VideoFrame.from_ndarray(out, format="bgr24")


# ---------------------------------------------------------------------------
# Halaman: ?page=beranda (default) atau ?page=tentang
# ---------------------------------------------------------------------------
st.session_state.setdefault("mode", None)
st.session_state.setdefault("file_terakhir", None)
st.session_state.setdefault("up_n", 0)  # ganti angka ini = uploader kosong lagi

halaman = st.query_params.get("page", "beranda")


def hapus_file():
    st.session_state.up_n += 1  # key uploader baru -> file lama terhapus
    st.session_state.file_terakhir = None
    st.session_state.mode = None


def pilih_kamera():
    st.session_state.mode = "kamera"
    st.session_state.auto_start = True  # kamera langsung menyala sekali


st.markdown(
    f"""
    <nav class="site-header" aria-label="Navigasi utama">
      <a class="site-brand" href="?page=beranda" target="_self">
        <span class="brand-symbol" aria-hidden="true"><i></i><i></i><i></i></span>
        <strong>Color Detection</strong>
      </a>
      <div class="site-nav">
        <a class="{'active' if halaman != 'tentang' else ''}" href="?page=beranda" target="_self">Beranda</a>
        <a class="{'active' if halaman == 'tentang' else ''}" href="?page=tentang" target="_self">Tentang</a>
      </div>
    </nav>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Halaman Tentang: latar belakang dan tim
# ---------------------------------------------------------------------------
if halaman == "tentang":
    st.markdown(
        f"""
        <section class="about" id="tentang">
          <h2>Kenapa kami membuat Color Detection?</h2>
          <p>Warna ada di mana-mana, tetapi mengenalinya tidak selalu mudah. Anak yang sedang
          belajar, orang dengan buta warna parsial, atau siapa saja yang melihat benda dalam
          cahaya redup bisa kesulitan memastikan warna sebuah benda. Kami ingin membuat alat
          sederhana yang menyebutkan nama warna dengan kata-kata, cukup lewat foto atau kamera.</p>
          <p>Aplikasi ini kami kerjakan sebagai proyek mata kuliah Data Mining di Universitas Riau.
          Lewat proyek ini kami mempelajari alur lengkap sistem deep learning: menyiapkan
          dataset citra, melakukan preprocessing dan augmentasi ramah-warna, melatih model
          Convolutional Neural Network (CNN) dengan Transfer Learning, lalu membangun
          aplikasinya dengan Streamlit.</p>

          <div class="about-goals">
            <div class="about-goal"><b>Mudah dipakai</b>
              <span>Unggah foto atau buka kamera, hasilnya langsung muncul tanpa perlu menebak.</span></div>
            <div class="about-goal"><b>Hasil yang jelas</b>
              <span>Nama warna, kode RGB dan HEX, serta tingkat keyakinan ditampilkan bersama.</span></div>
            <div class="about-goal"><b>Jujur soal batasan</b>
              <span>Kami menjelaskan kapan hasil bisa meleset, misalnya saat cahaya redup.</span></div>
          </div>

          <span class="about-label">Tim Pengembang</span>
          <h2>Kelompok Warna</h2>
          <div class="team">{kartu_tim()}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.stop()  # halaman Tentang selesai, bagian Beranda di bawah tidak dijalankan

# ---------------------------------------------------------------------------
# Halaman Beranda
# ---------------------------------------------------------------------------
with st.container(key="landing-layout"):
    kolom_keterangan, kolom_aksi = st.columns([1.2, .8], gap="large")

    with kolom_keterangan:
        st.markdown(
            f"""
            <div class="hero2" id="beranda">
              <div class="h-text">
                <h1>Kenali <span class="accent">warna </span>benda <br>di sekitarmu.</h1>
                <p>Ambil foto atau arahkan kamera ke sebuah benda. Aplikasi menyebutkan nama
                warnanya dengan kata-kata, jadi kamu tidak perlu menebak.</p>
                <div class="pelangi" aria-hidden="true"></div>
              </div>
              <div class="h-art">{ILUSTRASI}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kolom_aksi:
        with st.container(key="action-panel"):
            st.markdown(
                """
                <div class="action-heading">
                  <h2>Mulai Deteksi Warna</h2>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(key="up_wrap"):
                file = st.file_uploader(
                    "Unggah gambar",
                    type=["jpg", "jpeg", "png"],
                    key=f"up_file_{st.session_state.up_n}",
                    label_visibility="collapsed",
                )
                if file is not None:
                    st.button("✕", key="hapus_file", on_click=hapus_file, help="Hapus gambar")
            st.caption("JPG, JPEG, atau PNG. Ukuran maksimal 200 MB.")
            st.button(
                "Buka Kamera",
                key="btn_kamera",
                on_click=pilih_kamera,
                use_container_width=True,
            )
            st.caption("Izinkan akses kamera.")

# file baru dipilih -> tampilkan hasilnya; file dihapus -> kembali ke awal
if file is not None:
    ciri = (file.name, file.size)
    if ciri != st.session_state.file_terakhir:
        st.session_state.file_terakhir = ciri
        st.session_state.mode = "upload"
else:
    st.session_state.file_terakhir = None
    if st.session_state.mode == "upload":
        st.session_state.mode = None

mode = st.session_state.mode

if mode == "upload" and file is not None:
    st.markdown('<div class="kerja-judul"><b>Hasil gambar</b></div>', unsafe_allow_html=True)
    try:
        arr = load_image_rgb_safe(file)
    except Exception:
        st.error("File rusak atau tidak bisa dibaca. Coba unggah ulang atau pakai file lain.")
        st.stop()

    with st.spinner("Menganalisis objek dengan CNN..."):
        objek_rgb, mask = area_objek_otomatis(arr)
        hasil = predict_color(objek_rgb, mask=mask, orig_rgb=arr)

    preview = arr.copy()
    kontur, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
    tebal = max(2, arr.shape[1] // 200)
    cv2.drawContours(preview, kontur, -1, (0, 0, 0), tebal + 3)
    cv2.drawContours(preview, kontur, -1, (255, 255, 255), tebal)

    with st.container(key="hasil-layout"):
        gambar_col, hasil_col = st.columns([1.5, 1], gap="large")
        with gambar_col:
            st.image(preview, use_container_width=True)
            st.caption("Garis putih menandai area benda yang dianalisis otomatis.")
        with hasil_col:
            tampilkan_hasil(hasil)

elif mode == "kamera":
    st.markdown('<div class="kerja-judul"><b>Kamera</b></div>', unsafe_allow_html=True)
    kamera_col, tips_col = st.columns([1.7, 1], gap="large")
    with kamera_col:
        auto = st.session_state.pop("auto_start", False)
        mirror_kamera = st.toggle("Mirror kamera (tampilan cermin)", value=False)
        ctx = webrtc_streamer(
            key="color-detector",
            video_processor_factory=ColorProcessor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 1280, "min": 640},
                    "height": {"ideal": 720, "min": 480},
                    "frameRate": {"ideal": 30, "max": 30},
                },
                "audio": False,
            },
            video_receiver_size=1,
            async_processing=True,
            desired_playing_state=True if auto else None,
        )
        if ctx.video_processor:
            ctx.video_processor.mirror = mirror_kamera
    with tips_col:
        st.markdown("### Cara memakai")
        st.markdown(
            """
            <ol class="steps">
              <li><b>Izinkan akses kamera</b> saat browser meminta. Jika video belum jalan, klik START.</li>
              <li><b>Taruh benda di dalam kotak.</b> Bagian yang gelap di luar kotak tidak dianalisis.</li>
              <li><b>Baca nama warna di bawah kotak.</b> Hasil dihitung dari beberapa frame terakhir agar tidak berkedip.</li>
              <li><b>Cari cahaya yang cukup.</b> Warna yang sama bisa terbaca berbeda di ruangan redup.</li>
            </ol>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Tentang sistem (lipat, di bagian bawah Beranda)
# ---------------------------------------------------------------------------
with st.expander("Tentang sistem ini"):
    st.markdown(
        """
        <div class="doc">
          <h3>Apa itu Color Detection?</h3>
          <ul style="list-style:none;padding-left:0">
            <li>Color Detection adalah aplikasi yang mengenali warna dominan sebuah benda
            dari foto atau kamera, lalu menyebutkan namanya dengan kata-kata.
            Cocok untuk belajar nama warna, membantu penyandang buta warna, atau sekadar
            memastikan warna sebuah benda.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    meta = muat_metadata()
    if meta is None:
        st.warning(
            "Metadata model belum tersedia (models/metadata.json). "
            "Informasi model tidak dapat ditampilkan."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Algoritma", meta.get("algoritma", "CNN"))
        vp = str(meta.get("versi_pipeline", "Transfer Learning CNN"))
        ringkas = "Transfer Learning" if "Transfer Learning" in vp else vp
        c2.metric("Strategi Pelatihan", ringkas, help=vp)  # versi lengkap muncul saat ikon (?) dihover
        c3.metric("Input Citra", meta.get("urutan_kanal", "224×224 RGB"))
        akurasi = meta.get("akurasi_test")
        c4.metric("Accuracy (test set)", f"{akurasi:.1%}" if akurasi is not None else "-")
        kelas = meta.get("kelas", [])
        st.markdown(f"### {len(kelas)} warna yang dikenali")
        kartu = "".join(
            f'<div class="kelas"><i style="--c:{hex_kelas(k)}"></i><span>{escape(str(k))}</span></div>'
            for k in kelas
        )
        st.markdown(f'<div class="kelas-grid">{kartu}</div>', unsafe_allow_html=True)

    kiri, tengah, kanan = st.columns(3, gap="large")
    with kiri:
        st.markdown(
            """
            <div class="doc">
              <h3>Cara kerja</h3>
              <ul>
                <li><b>Ambil gambar.</b> Unggah foto atau arahkan kamera ke benda.</li>
                <li><b>Pilih area benda.</b> Sistem memisahkan benda dari latarnya, atau memakai kotak di tengah layar saat kamera.</li>
                <li><b>Preprocessing citra.</b> Citra benda diubah ukurannya menjadi 224×224 piksel RGB dan dinormalisasi sesuai standar jaringan saraf konvolusional.</li>
                <li><b>Klasifikasi CNN.</b> Model Deep Learning CNN (Transfer Learning) mengekstraksi fitur visual warna secara otomatis untuk memetakan benda ke 1 dari 11 kelas warna.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tengah:
        st.markdown(
            """
            <div class="doc">
              <h3>Cara membaca hasil</h3>
              <ul>
                <li><b>Nama warna</b> adalah warna dominan benda.</li>
                <li><b>RGB dan HEX</b> adalah kode angka warna yang terdeteksi, bisa dipakai untuk desain.</li>
                <li><b>Tingkat keyakinan</b> menunjukkan seberapa yakin sistem pada satu gambar. Ini bukan jaminan benar.</li>
                <li><b>Accuracy</b> adalah ketepatan sistem pada seluruh data uji, bukan pada satu gambar.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kanan:
        st.markdown(
            """
            <div class="doc">
              <h3>Tips dan batasan</h3>
              <ul>
                <li>Satu gambar hanya menghasilkan satu warna dominan.</li>
                <li>Pakai cahaya yang cukup. Ruangan redup bisa mengubah hasil.</li>
                <li>Taruh benda di tengah dengan latar yang sederhana.</li>
                <li>Warna yang berdekatan, misalnya merah dan oranye, bisa tertukar.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
