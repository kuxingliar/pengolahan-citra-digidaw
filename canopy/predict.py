import os
import joblib
import numpy as np
from .preprocess import resize_kerja, preprocess
from .segment import seg_hsv
from .morph import refine_mask, tepi_canny
from .features import fitur_grid, PS


def muat_model(model_dir):
    return {k: joblib.load(os.path.join(model_dir, f'{k}.joblib')) for k in ('scaler', 'svm', 'knn')}


def prediksi_grid(img, scaler, clf, ps=PS):
    """Patch ps x ps tanpa tumpang tindih; kembalikan mask 0/255."""
    gh, gw = img.shape[0] // ps, img.shape[1] // ps
    p = clf.predict(scaler.transform(fitur_grid(img, ps))).reshape(gh, gw).astype(np.uint8)
    return np.kron(p, np.ones((ps, ps), dtype=np.uint8)) * 255


def predict_image(img_bgr, models, model='svm', gsd_cm=None, clip=2.0, tile=8, sigma_thr=20,
                  hsv_lo=(30, 60, 30), hsv_hi=(85, 255, 255), k_open=3, k_close=7, min_area=200):
    """img_bgr: citra BGR ukuran bebas. gsd_cm: GSD citra asli (cm/px), opsional."""
    w0 = img_bgr.shape[1]
    kerja = resize_kerja(img_bgr)
    pre, sigma = preprocess(kerja, clip, tile, sigma_thr)
    hsv_raw = seg_hsv(pre, hsv_lo, hsv_hi)
    hsv_mor = refine_mask(hsv_raw, k_open, k_close, min_area)
    tepi = tepi_canny(pre)
    mask = prediksi_grid(pre, models['scaler'], models[model])
    mh, mw = mask.shape
    overlay = pre[:mh, :mw].copy()
    overlay[mask > 0] = (0.5 * overlay[mask > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    luas = None
    if gsd_cm:
        luas = float((mask > 0).sum()) * (gsd_cm / 100.0 * w0 / kerja.shape[1]) ** 2
    return {
        'pct_model': float(mask.mean() / 255 * 100),
        'pct_hsv_morfologi': float(hsv_mor[:mh, :mw].mean() / 255 * 100),
        'luas_m2': luas,
        'sigma_derau': float(sigma),
        'gambar': {'asli': kerja, 'praproses': pre, 'hsv': hsv_raw, 'tepi': tepi,
                   'morfologi': hsv_mor, 'mask_model': mask, 'overlay': overlay},
    }
