"""Demo Streamlit: Analisis Tutupan Kanopi Pohon di Lingkungan Kampus Menggunakan Metode Support Vector Machine dan K-Nearest Neighbor Berbasis Citra Drone.

Jalankan dari folder proyek (yang berisi canopy/ dan models/):
    streamlit run app.py
"""
import json
import os

import cv2
import numpy as np
import streamlit as st

from canopy import muat_model, predict_image

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'models')

TAHAP = [('asli', '1. Citra asli (1024 px)'), ('praproses', '2. Praproses (CLAHE)'),
         ('hsv', '3. Segmentasi HSV'), ('tepi', '4. Tepi Canny'),
         ('morfologi', '5. Morfologi (HSV)'), ('mask_model', '6. Mask klasifikasi'),
         ('overlay', '7. Overlay kanopi')]


@st.cache_resource
def ambil_model():
    return muat_model(MODEL_DIR)


def ke_rgb(g):
    return cv2.cvtColor(g, cv2.COLOR_BGR2RGB) if g.ndim == 3 else g


def angka(x, d=2):
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    return f'{x:,.{d}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


CSS = """
<style>
.block-container {padding-top: 3.5rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1E3F9E 0%, #3C67BF 55%, #5284FF 100%);
       border-radius: 22px; padding: 30px 36px; color: white; margin-bottom: 22px;
       box-shadow: 0 10px 30px rgba(30, 63, 158, .25);}
.hero h1 {color: white; font-size: 2.1rem; font-weight: 800; margin: 0 0 4px 0; padding: 0;
          letter-spacing: .5px; text-transform: uppercase;}
.hero .sub {font-style: italic; opacity: .9; font-size: 1.02rem; text-transform: uppercase; letter-spacing: .5px;}
.chips {margin-top: 16px;}
.chip {display: inline-block; background: rgba(255, 255, 255, .18); border: 1px solid rgba(255, 255, 255, .35);
       border-radius: 999px; padding: 4px 13px; margin: 0 6px 6px 0; font-size: .85rem;}
.kartu {background: white; border-radius: 18px; padding: 18px 20px; height: 100%;
        box-shadow: 0 4px 16px rgba(11, 22, 56, .08);}
.kartu .ikon {font-size: 1.6rem;}
.kartu .label {color: #5B6785; font-size: .85rem; font-weight: 600; text-transform: uppercase; letter-spacing: .4px;}
.kartu .nilai {color: #3C67BF; font-size: 2rem; font-weight: 800; line-height: 1.2;}
.kartu .ket {color: #5B6785; font-size: .85rem;}
.kartu.utama {background: #3C67BF;}
.kartu.utama .label, .kartu.utama .ket {color: #E6EEFF;}
.kartu.utama .nilai {color: white;}
.bar {background: #E6EEFF; border-radius: 99px; height: 9px; margin-top: 8px;}
.bar > div {background: #3C67BF; border-radius: 99px; height: 9px;}
.kartu.utama .bar {background: rgba(255,255,255,.3);} .kartu.utama .bar > div {background: white;}
.judul {font-size: 1.25rem; font-weight: 800; color: #0B1638; margin: 26px 0 10px 0; text-transform: uppercase; letter-spacing: .4px;}
.langkah {font-size: 2rem; font-weight: 800; color: #9FB8EA;}
[data-testid="stSidebar"] {background: #0B1638;}
[data-testid="stSidebar"] * {color: #E6EEFF !important;}
[data-testid="stSidebar"] input {color: #0B1638 !important;}
[data-testid="stFileUploaderDropzone"] {background: white; border: 2px dashed #9FB8EA; border-radius: 16px;}
[data-testid="stImage"] img {border-radius: 12px;}
.stDownloadButton button {background: #3C67BF; color: white; border-radius: 999px; border: none; padding: 8px 22px;}
</style>
"""


def kartu(ikon, label, nilai, ket='', persen=None, utama=False):
    bar = f'<div class="bar"><div style="width:{min(persen, 100):.1f}%"></div></div>' if persen is not None else ''
    return (f'<div class="kartu{" utama" if utama else ""}"><div class="ikon">{ikon}</div>'
            f'<div class="label">{label}</div><div class="nilai">{nilai}</div>{bar}'
            f'<div class="ket">{ket}</div></div>')


st.set_page_config(page_title='Tutupan Kanopi Kampus UHO', page_icon='🌳', layout='wide')
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>🌳 Analisis Tutupan Kanopi Pohon di Lingkungan Kampus</h1>'
    '<div class="sub">Metode Support Vector Machine dan K-Nearest Neighbor Berbasis Citra Drone</div>'
    '<div class="chips"><span class="chip">CLAHE</span><span class="chip">Segmentasi HSV</span>'
    '<span class="chip">Morfologi</span><span class="chip">Patch 32×32</span>'
    '<span class="chip">18 ciri HSV · GLCM · LAB</span><span class="chip">SVM / KNN</span></div></div>',
    unsafe_allow_html=True)

with st.sidebar:
    st.markdown('## ⚙️ Parameter')
    model = st.radio('Model klasifikasi', ['SVM', 'KNN'], horizontal=True)
    gsd = st.number_input('GSD asli (cm/px), 0 jika tidak diketahui', min_value=0.0, value=4.1, step=0.1)
    st.markdown('**Praproses CLAHE**')
    clip = st.slider('clipLimit', 1.0, 8.0, 2.0, 0.5)
    tile = st.slider('Ukuran tile', 2, 16, 8, 2)
    st.markdown('**Morfologi**')
    k_open = st.slider('Kernel opening', 1, 15, 3, 2)
    k_close = st.slider('Kernel closing', 1, 31, 7, 2)
    info_path = os.path.join(MODEL_DIR, 'info_model.json')
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        st.divider()
        st.caption(f"Model dilatih {info.get('dilatih', '-')} pada {angka(info.get('n_patch', 0), 0)} patch "
                   f"dari {len(info.get('foto', []))} foto beranotasi.")

up = st.file_uploader('Unggah citra drone (JPG/PNG)', type=['jpg', 'jpeg', 'png'])
if up is None:
    c = st.columns(3)
    for col, (n, t, k) in zip(c, [('01', 'Unggah foto drone', 'Foto tegak lurus dari atas, format JPG atau PNG.'),
                                  ('02', 'Atur parameter', 'Pilih SVM atau KNN, ubah CLAHE dan morfologi di samping.'),
                                  ('03', 'Lihat hasil', 'Persen tutupan, luas kanopi, tiap tahap, dan overlay.')]):
        col.markdown(f'<div class="kartu"><div class="langkah">{n}</div><div class="nilai" style="font-size:1.2rem">{t}</div>'
                     f'<div class="ket">{k}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="judul">Kinerja model (validasi leave-one-block-out)</div>', unsafe_allow_html=True)
    c = st.columns(4)
    for col, a in zip(c, [('🏆', 'IoU SVM', '0,609', 'Dice 0,757', None, True), ('🧭', 'IoU KNN', '0,578', 'Dice 0,733'),
                          ('🎨', 'IoU HSV + morfologi', '0,550', 'pembanding tanpa pembelajaran'),
                          ('🧩', 'Akurasi patch SVM', '0,937', 'F1 0,860')]):
        col.markdown(kartu(*a), unsafe_allow_html=True)
    st.stop()

img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error('File tidak dapat dibaca sebagai citra.')
    st.stop()

with st.spinner('Memproses citra...'):
    r = predict_image(img, ambil_model(), model.lower(), gsd_cm=gsd or None,
                      clip=clip, tile=int(tile), k_open=int(k_open), k_close=int(k_close))

c = st.columns(4)
c[0].markdown(kartu('🌳', f'Tutupan kanopi ({model})', f"{angka(r['pct_model'])}%", 'hasil klasifikasi patch',
                    r['pct_model'], utama=True), unsafe_allow_html=True)
c[1].markdown(kartu('🎨', 'HSV + morfologi', f"{angka(r['pct_hsv_morfologi'])}%", 'pembanding tanpa pembelajaran',
                    r['pct_hsv_morfologi']), unsafe_allow_html=True)
if r['luas_m2']:
    c[2].markdown(kartu('📐', 'Luas kanopi', f"{angka(r['luas_m2'], 0)} m²", f"≈ {angka(r['luas_m2'] / 1e4, 2)} ha"),
                  unsafe_allow_html=True)
else:
    c[2].markdown(kartu('📐', 'Luas kanopi', '–', 'isi GSD di samping'), unsafe_allow_html=True)
c[3].markdown(kartu('📡', 'Derau (sigma)', angka(r['sigma_derau'], 1), 'Gaussian aktif jika > 20'), unsafe_allow_html=True)

st.markdown('<div class="judul">Sebelum dan sesudah</div>', unsafe_allow_html=True)
a, b = st.columns(2)
a.image(ke_rgb(r['gambar']['asli']), caption='Citra asli', width='stretch')
b.image(ke_rgb(r['gambar']['overlay']), caption=f'Kanopi terdeteksi {model} (hijau)', width='stretch')
ok, buf = cv2.imencode('.png', r['gambar']['overlay'])
st.download_button('⬇️ Unduh overlay (PNG)', buf.tobytes(), file_name=f'overlay_{os.path.splitext(up.name)[0]}.png',
                   mime='image/png')

st.markdown('<div class="judul">Hasil tiap tahap</div>', unsafe_allow_html=True)
for i in range(0, len(TAHAP), 4):
    cols = st.columns(4)
    for col, (k, judul) in zip(cols, TAHAP[i:i + 4]):
        col.image(ke_rgb(r['gambar'][k]), caption=judul, width='stretch')
