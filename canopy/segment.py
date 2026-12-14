import cv2
import numpy as np


def seg_hsv(im, lo=(30, 60, 30), hi=(85, 255, 255)):
    """Segmentasi vegetasi dengan ambang HSV (H 30-85, S >= 60)."""
    return cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), np.array(lo), np.array(hi))
