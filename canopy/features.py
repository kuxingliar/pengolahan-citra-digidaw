import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

PS = 32
GLCM_PROPS = ['contrast', 'homogeneity', 'energy', 'correlation']
FEAT_NAMES = (['h_mean', 's_mean', 'v_mean', 'h_std', 's_std', 'v_std', 'hijau_prop'] +
              [f'{p}_{s}' for p in GLCM_PROPS for s in ('mean', 'std')] +
              ['a_mean', 'a_std', 'b_mean'])


def ekstrak_fitur(patch_bgr, distances=(1, 3), angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)):
    """18 ciri: HSV mean/std (6), proporsi hijau (1), GLCM 4 properti x mean/std (8), LAB a* mean/std dan b* mean (3)."""
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    warna = [hsv[..., i].mean() for i in range(3)] + [hsv[..., i].std() for i in range(3)]
    hijau_p = np.mean((hsv[..., 0] >= 30) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 60))
    gray32 = (cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) // 8).astype(np.uint8)
    glcm = graycomatrix(gray32, distances=distances, angles=angles, levels=32, symmetric=True, normed=True)
    tekstur = []
    for p in GLCM_PROPS:
        v = graycoprops(glcm, p)
        tekstur += [v.mean(), v.std()]
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_c = [lab[..., 1].mean(), lab[..., 1].std(), lab[..., 2].mean()]
    return np.array(warna + [hijau_p] + tekstur + lab_c, dtype=np.float32)


def fitur_grid(img, ps=PS):
    h, w = img.shape[:2]
    return np.vstack([ekstrak_fitur(img[y:y + ps, x:x + ps])
                      for y in range(0, h - ps + 1, ps) for x in range(0, w - ps + 1, ps)])
