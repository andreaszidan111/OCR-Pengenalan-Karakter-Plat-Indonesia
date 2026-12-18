import re
import numpy as np
import streamlit as st
import easyocr
import torch

ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@st.cache_resource(show_spinner="Memuat model EasyOCR pertama kali...")
def load_reader():
    """Memuat EasyOCR sekali selama aplikasi berjalan."""
    use_gpu = torch.cuda.is_available()
    return easyocr.Reader(["en"], gpu=use_gpu, verbose=False)


def baca_plat_easyocr(reader, image):
    """
    Membaca citra plat menggunakan EasyOCR.
    Mengikuti pendekatan notebook: gabungkan kandidat teks dan pilih baris utama.
    """
    if image is None:
        return "", 0.0, []

    results = reader.readtext(
        image,
        allowlist=ALLOWLIST,
        detail=1,
        paragraph=False
    )

    height = image.shape[0]
    candidates = []

    for bbox, text, confidence in results:
        ys = [point[1] for point in bbox]
        xs = [point[0] for point in bbox]
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())

        if cleaned:
            candidates.append((
                min(xs),
                float(np.mean(ys)),
                max(ys) - min(ys),
                cleaned,
                float(confidence)
            ))

    if not candidates:
        return "", 0.0, results

    max_height = max(item[2] for item in candidates)
    main_row = [
        item for item in candidates
        if item[2] >= 0.45 * max_height and item[1] <= 0.78 * height
    ]
    main_row = sorted(main_row or candidates, key=lambda item: item[0])

    final_text = "".join(item[3] for item in main_row)
    average_confidence = float(np.mean([item[4] for item in main_row]))

    return final_text, average_confidence, results
