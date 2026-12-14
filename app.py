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


st.set_page_config(page_title='Deteksi Tutupan Kanopi Pohon', page_icon='🌳', layout='wide')
st.title('Deteksi Tutupan Kanopi Pohon dari Citra Drone')
st.caption('Unggah foto drone baru, lalu model SVM atau KNN memperkirakan persen dan luas kanopi pohon. '
           'Kelompok 7 · Analisis Tutupan Kanopi Pohon di Lingkungan Kampus Menggunakan Metode '
           'Support Vector Machine dan K-Nearest Neighbor Berbasis Citra Drone')

with st.sidebar:
    st.header('Parameter')
    model = st.radio('Model', ['SVM', 'KNN'], horizontal=True,
                     help='SVM RBF (IoU 0,609) atau KNN k = 5 (IoU 0,578).')
    gsd = st.number_input('GSD (cm/px)', min_value=0.0, value=4.1, step=0.1,
                          help='Ukuran satu piksel di lapangan. Isi 0 jika tidak diketahui; luas tidak dihitung.')
    st.subheader('CLAHE', divider='gray')
    clip = st.slider('clipLimit', 1.0, 8.0, 2.0, 0.5, help='Batas penguatan kontras lokal.')
    tile = st.slider('Ukuran tile', 2, 16, 8, 2, help='Jumlah petak per sisi citra.')
    st.subheader('Morfologi', divider='gray')
    k_open = st.slider('Kernel opening', 1, 15, 3, 2, help='Menghapus bintik kecil.')
    k_close = st.slider('Kernel closing', 1, 31, 7, 2, help='Menutup lubang di dalam tajuk.')
    info_path = os.path.join(MODEL_DIR, 'info_model.json')
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        st.caption(f"Model dilatih {info.get('dilatih', '-')} pada {angka(info.get('n_patch', 0), 0)} patch "
                   f"dari {len(info.get('foto', []))} foto beranotasi.")

up = st.file_uploader('Unggah citra drone', type=['jpg', 'jpeg', 'png'])
if up is None:
    with st.container(border=True):
        st.markdown('**Cara kerja**')
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown('**1. Praproses**  \nCLAHE pada kanal L (LAB)')
        c2.markdown('**2. Segmentasi**  \nAmbang HSV + morfologi')
        c3.markdown('**3. Ciri patch 32×32**  \n18 ciri: HSV, GLCM, LAB')
        c4.markdown('**4. Klasifikasi**  \nSVM atau KNN → % dan luas')
    st.info('Unggah citra drone (tegak lurus dari atas) untuk mulai.')
    st.stop()

img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error('File tidak dapat dibaca sebagai citra.')
    st.stop()

with st.spinner('Memproses citra...'):
    r = predict_image(img, ambil_model(), model.lower(), gsd_cm=gsd or None,
                      clip=clip, tile=int(tile), k_open=int(k_open), k_close=int(k_close))

c1, c2, c3, c4 = st.columns(4)
c1.metric(f'Tutupan kanopi ({model})', f"{angka(r['pct_model'])}%", border=True)
c2.metric('Tutupan HSV + morfologi', f"{angka(r['pct_hsv_morfologi'])}%", border=True,
          help='Pembanding tanpa pembelajaran.')
if r['luas_m2']:
    c3.metric('Luas kanopi', f"{angka(r['luas_m2'], 0)} m²", f"≈ {angka(r['luas_m2'] / 1e4)} ha",
              delta_color='off', border=True)
else:
    c3.metric('Luas kanopi', '–', 'isi GSD', delta_color='off', border=True)
c4.metric('Derau (sigma)', angka(r['sigma_derau'], 1), border=True,
          help='Filter Gaussian hanya aktif jika sigma > 20.')

tab1, tab2 = st.tabs(['Hasil', 'Tiap tahap'])
with tab1:
    a, b = st.columns(2)
    a.image(ke_rgb(r['gambar']['asli']), caption='Citra asli', width='stretch')
    b.image(ke_rgb(r['gambar']['overlay']), caption=f'Kanopi terdeteksi {model} (hijau)', width='stretch')
    ok, buf = cv2.imencode('.png', r['gambar']['overlay'])
    st.download_button('Unduh overlay (PNG)', buf.tobytes(),
                       file_name=f'overlay_{os.path.splitext(up.name)[0]}.png', mime='image/png')
with tab2:
    for i in range(0, len(TAHAP), 4):
        cols = st.columns(4)
        for col, (k, judul) in zip(cols, TAHAP[i:i + 4]):
            col.image(ke_rgb(r['gambar'][k]), caption=judul, width='stretch')
