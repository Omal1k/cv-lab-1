import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cv2

ROOT = "count-coins-and-faces"
TRAIN_DIR = os.path.join(ROOT, "train")
TEST_DIR  = os.path.join(ROOT, "test")
TRAIN_CSV = os.path.join(ROOT, "train.csv")
TEST_CSV  = os.path.join(ROOT, "test.csv")
SAMPLE_SUB = os.path.join(ROOT, "sample_submission.csv")
IMG_SIZE = 512


def find_image(image_id: str, folder: str) -> str | None:
    for ext in ["", ".jpg", ".jpeg", ".png"]:
        p = os.path.join(folder, image_id + ext)
        if os.path.isfile(p):
            return p
    matches = glob.glob(os.path.join(folder, image_id + "*"))
    return matches[0] if matches else None


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def feat_hough(gray) -> dict:
    f = {}
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    for dp, p2 in [(1.2, 30), (1.2, 50), (1.5, 40), (2.0, 60)]:
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=dp,
                                   minDist=30, param1=100, param2=p2,
                                   minRadius=10, maxRadius=IMG_SIZE // 3)
        n = 0 if circles is None else circles.shape[1]
        f[f"hough_{dp}_{p2}"] = n
    return f


def feat_haar(gray) -> dict:
    f = {}
    frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    alt2    = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

    f["haar_frontal"] = len(frontal.detectMultiScale(gray, 1.1, 4, minSize=(25, 25)))
    f["haar_alt2"]    = len(alt2.detectMultiScale(gray, 1.05, 4, minSize=(25, 25)))
    f["haar_profile"] = len(profile.detectMultiScale(gray, 1.1, 3, minSize=(25, 25)))
    flipped = cv2.flip(gray, 1)
    f["haar_profile_flip"] = len(profile.detectMultiScale(flipped, 1.1, 3, minSize=(25, 25)))

    return f


def feat_contours(gray) -> dict:
    f = {}
    h, w = gray.shape
    total = h * w

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=2)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid = [c for c in cnts if 0.005 * total < cv2.contourArea(c) < 0.4 * total]
    f["filt_cnt_n"] = len(valid)
    if valid:
        areas = np.array([cv2.contourArea(c) for c in valid])
        f["filt_cnt_area_mean"] = areas.mean() / total
        f["filt_cnt_area_std"]  = areas.std() / total
    else:
        f["filt_cnt_area_mean"] = 0
        f["filt_cnt_area_std"]  = 0

    return f



def feat_cc(gray) -> dict:
    f = {}
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel, iterations=2)
    n, _ = cv2.connectedComponents(clean)
    f["cc_otsu_morph"] = n - 1
    return f

def extract_features(img_bgr: np.ndarray, obj_type: str) -> dict:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    feats = {}
    feats.update(feat_hough(gray))
    feats.update(feat_haar(gray))
    feats.update(feat_contours(gray))
    feats.update(feat_cc(gray))
    feats["is_coins"] = int(obj_type == "coins")
    return feats


def build_dataframe(csv_path, img_dir, has_target):
    df = pd.read_csv(csv_path)
    rows = []
    for i, row in df.iterrows():
        path = find_image(row["image_id"], img_dir)
        if path is None:
            print(f"[WARN] skip {row['image_id']}")
            continue
        img = load_image(path)
        feats = extract_features(img, row["type"])
        feats["image_id"] = row["image_id"]
        if has_target:
            feats["count"] = row["count"]
        rows.append(feats)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(df)}")
    print(f"  done: {len(rows)}/{len(df)}")
    return pd.DataFrame(rows)


