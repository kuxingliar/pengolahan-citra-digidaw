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


st.set_page_config(page_title='Tutupan Kanopi Kampus UHO', layout='wide')
st.title('Analisis Tutupan Kanopi Pohon di Lingkungan Kampus')
st.caption('Metode Support Vector Machine dan K-Nearest Neighbor Berbasis Citra Drone')
st.caption('Praproses CLAHE, segmentasi HSV, morfologi, lalu klasifikasi patch 32×32 '
           '(ciri HSV, GLCM, dan LAB) dengan SVM atau k-NN.')

with st.sidebar:
    st.header('Parameter')
    model = st.radio('Model', ['SVM', 'KNN'])
    gsd = st.number_input('GSD asli (cm/px), 0 jika tidak diketahui', min_value=0.0, value=4.1, step=0.1)
    clip = st.slider('CLAHE clipLimit', 1.0, 8.0, 2.0, 0.5)
    tile = st.slider('CLAHE tile', 2, 16, 8, 2)
    k_open = st.slider('Morfologi: kernel opening', 1, 15, 3, 2)
    k_close = st.slider('Morfologi: kernel closing', 1, 31, 7, 2)
    info_path = os.path.join(MODEL_DIR, 'info_model.json')
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        st.caption(f"Model dilatih {info.get('dilatih', '-')} pada {info.get('n_patch', '-')} patch "
                   f"dari {len(info.get('foto', []))} foto beranotasi.")

up = st.file_uploader('Unggah citra drone', type=['jpg', 'jpeg', 'png'])
if up is None:
    st.info('Unggah citra drone untuk mulai.')
    st.stop()

img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error('File tidak dapat dibaca sebagai citra.')
    st.stop()

with st.spinner('Memproses citra...'):
    r = predict_image(img, ambil_model(), model.lower(), gsd_cm=gsd or None,
                      clip=clip, tile=int(tile), k_open=int(k_open), k_close=int(k_close))

c1, c2, c3, c4 = st.columns(4)
c1.metric(f'Tutupan ({model})', f"{r['pct_model']:.2f}%")
c2.metric('Tutupan (HSV + morfologi)', f"{r['pct_hsv_morfologi']:.2f}%")
c3.metric('Luas kanopi', f"{r['luas_m2']:.1f} m²" if r['luas_m2'] else 'butuh GSD',
          f"{r['luas_m2'] / 1e4:.4f} ha" if r['luas_m2'] else None, delta_color='off')
c4.metric('Derau (sigma)', f"{r['sigma_derau']:.1f}")

st.subheader('Hasil tiap tahap')
for i in range(0, len(TAHAP), 4):
    cols = st.columns(4)
    for col, (k, judul) in zip(cols, TAHAP[i:i + 4]):
        col.image(ke_rgb(r['gambar'][k]), caption=judul, width='stretch')

ok, buf = cv2.imencode('.png', r['gambar']['overlay'])
st.download_button('Unduh overlay (PNG)', buf.tobytes(), file_name=f'overlay_{os.path.splitext(up.name)[0]}.png',
                   mime='image/png')
