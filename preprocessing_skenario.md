import cv2
import numpy as np


def deskew_plat(gray_img):
    """Meluruskan kemiringan citra berdasarkan garis dominan horizontal."""
    edges = cv2.Canny(gray_img, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=max(1, gray_img.shape[1] // 4),
        maxLineGap=10
    )

    if lines is None:
        return gray_img

    angles = [
        np.degrees(np.arctan2(y2 - y1, x2 - x1))
        for x1, y1, x2, y2 in lines.reshape(-1, 4)
    ]
    angles = [a for a in angles if -15.0 <= a <= 15.0]

    if not angles:
        return gray_img

    median_angle = float(np.median(angles))
    if abs(median_angle) < 1.5:
        return gray_img

    h, w = gray_img.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
    return cv2.warpAffine(
        gray_img, matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


def preprocessing_citra(img_bgr):
    """
    Menerapkan pipeline dari notebook:
    Grayscale -> Bilateral -> CLAHE -> Resize -> Deskew -> Unsharp Mask -> Adaptive Threshold.
    Input: citra BGR dari OpenCV.
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Citra kosong atau tidak dapat dibaca.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    bilateral = cv2.bilateralFilter(
        gray, d=5, sigmaColor=50, sigmaSpace=50
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(bilateral)

    h, w = enhanced.shape
    if w == h:
        resized = cv2.resize(
            enhanced, (360, 128), interpolation=cv2.INTER_CUBIC
        )
    else:
        scale = 128.0 / float(h)
        new_width = max(32, int(round(w * scale)))
        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(
            enhanced, (new_width, 128), interpolation=interpolation
        )

    deskewed = deskew_plat(resized)

    blur = cv2.GaussianBlur(deskewed, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(deskewed, 1.25, blur, -0.25, 0)

    binary = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        -5
    )

    return {
        "gray": gray,
        "bilateral": bilateral,
        "clahe": enhanced,
        "deskewed": deskewed,
        "sharpened": sharpened,
        "binary": binary,
        # Sesuai notebook, citra grayscale hasil resize/deskew/sharpen
        # menjadi input pipeline PCD untuk evaluasi OCR.
        "ocr_processed": sharpened
    }



def buat_variasi_eksperimen(img_bgr):
    """
    Membuat variasi citra untuk eksperimen EasyOCR.
    Setiap eksperimen dimulai dari citra asli.
    """
    # E1: Grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # E2: Grayscale + Bilateral Filter
    bilateral = cv2.bilateralFilter(
        gray, d=5, sigmaColor=50, sigmaSpace=50
    )

    # E3: Grayscale + CLAHE (tanpa bilateral)
    clahe_operator = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    )
    clahe = clahe_operator.apply(gray)

    # E4: Grayscale + CLAHE + Unsharp Masking
    blur = cv2.GaussianBlur(clahe, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(clahe, 1.25, blur, -0.25, 0)

    # E5: Pipeline lengkap dari fungsi sebelumnya
    full = preprocessing_citra(img_bgr)

    # E6: Pipeline lengkap + Adaptive Threshold
    binary = full["binary"]

    return {
        "E1 - Citra Asli": img_bgr,
        "E2 - Grayscale": gray,
        "E3 - Bilateral Filter": bilateral,
        "E4 - CLAHE": clahe,
        "E5 - Unsharp Masking": sharpened,
        "E6 - Pipeline Lengkap": full["ocr_processed"],
        "E7 - Adaptive Threshold": binary
    }