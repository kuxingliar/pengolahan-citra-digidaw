import cv2
from skimage.restoration import estimate_sigma

W_KERJA = 1024


def resize_kerja(im, w=W_KERJA):
    h0, w0 = im.shape[:2]
    return cv2.resize(im, (w, int(round(h0 * w / w0))), interpolation=cv2.INTER_AREA)


def clahe_lab(im, clip=2.0, tile=8):
    L, a, b = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2LAB))
    L = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(L)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


def preprocess(im, clip=2.0, tile=8, sigma_thr=20):
    """CLAHE pada kanal L; Gaussian 3x3 hanya jika derau (sigma) > sigma_thr."""
    out = clahe_lab(im, clip, tile)
    s = estimate_sigma(out.astype(float), channel_axis=-1, average_sigmas=True)
    if s > sigma_thr:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out, s
