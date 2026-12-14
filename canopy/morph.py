import cv2
import numpy as np


def refine_mask(m, k_open=3, k_close=7, min_area=200):
    """Opening, closing, lalu buang komponen terhubung kecil (< min_area piksel)."""
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    besar = np.where(st[:, cv2.CC_STAT_AREA] >= min_area)[0]
    besar = besar[besar > 0]
    return (np.isin(lab, besar) * 255).astype(np.uint8)


def tepi_canny(im, lo=100, hi=200):
    return cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0), lo, hi)
