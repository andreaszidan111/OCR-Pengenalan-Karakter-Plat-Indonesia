import cv2
import numpy as np
import streamlit as st
from PIL import Image
import pandas as pd
from preprocessing import buat_variasi_eksperimen

from preprocessing import preprocessing_citra
from ocr_engine import load_reader, baca_plat_easyocr


def hitung_edit_distance(gt, pred):
    """Menghitung Levenshtein Distance."""
    n, m = len(gt), len(pred)
    dp = list(range(m + 1))

    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i

        for j in range(1, m + 1):
            current = dp[j]
            cost = 0 if gt[i-1] == pred[j-1] else 1

            dp[j] = min(
                dp[j] + 1,
                dp[j-1] + 1,
                prev + cost
            )
            prev = current

    return dp[m]


st.set_page_config(
    page_title="OCR Plat Nomor Indonesia",
    page_icon="🚘",
    layout="wide"
)

st.title("🚘 OCR Plat Nomor Kendaraan Indonesia")
st.write(
    "Unggah citra plat nomor untuk menjalankan prapemrosesan citra "
    "dan pengenalan teks menggunakan EasyOCR."
)

st.info(
    "Aplikasi ini menjalankan EasyOCR langsung pada citra asli dan citra "
    "hasil prapemrosesan. Segmentasi contour manual dari notebook tidak "
    "digunakan sebagai input EasyOCR."
)

uploaded_file = st.file_uploader(
    "Unggah gambar plat nomor",
    type=["jpg", "jpeg", "png"]
)

with st.sidebar:
    st.header("Pengaturan")
    show_steps = st.checkbox("Tampilkan seluruh tahapan prapemrosesan", value=True)
    st.caption("Model EasyOCR dimuat saat pertama kali tombol proses dijalankan.")

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("Gambar tidak dapat dibaca. Coba unggah file JPG atau PNG lain.")
        st.stop()

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    st.subheader("Citra yang diunggah")
    st.image(image_rgb, caption="Citra asli", use_container_width=True)


# Masukkan label sebenarnya untuk menghitung akurasi.
ground_truth = st.text_input(
    "Label sebenarnya (Ground Truth)",
    placeholder="Contoh: F6797OB"
).strip().upper()

if st.button("Jalankan seluruh eksperimen", type="primary"):

    if not ground_truth:
        st.warning("Masukkan label sebenarnya terlebih dahulu.")
        st.stop()

    # Membuat variasi citra
    variasi = buat_variasi_eksperimen(image_bgr)

    # Memuat EasyOCR satu kali
    reader = load_reader()

    hasil = []
    gambar_hasil = {}

    with st.spinner("Menjalankan seluruh eksperimen OCR..."):

        for nama, img in variasi.items():

            prediksi, confidence, detail = baca_plat_easyocr(
                reader, img
            )

            jarak = hitung_edit_distance(
                ground_truth, prediksi
            )

            cer = jarak / max(1, len(ground_truth))
            char_accuracy = max(0, 1 - cer)

            hasil.append({
                "Eksperimen": nama,
                "Ground Truth": ground_truth,
                "Prediksi": prediksi,
                "Confidence (%)": round(confidence * 100, 2),
                "CER (%)": round(cer * 100, 2),
                "Character Accuracy (%)": round(
                    char_accuracy * 100, 2
                ),
                "Exact Match": prediksi == ground_truth
            })

            gambar_hasil[nama] = img

    df_hasil = pd.DataFrame(hasil)

    # Tabel perbandingan
    st.subheader("Hasil Perbandingan Eksperimen")

    st.dataframe(
        df_hasil,
        use_container_width=True,
        hide_index=True
    )

    # Eksperimen terbaik berdasarkan CER
    terbaik = df_hasil.sort_values(
        by=["CER (%)", "Confidence (%)"],
        ascending=[True, False]
    ).iloc[0]

    st.success(
        f"Eksperimen terbaik berdasarkan CER: "
        f"{terbaik['Eksperimen']}"
    )

    st.write(
        f"Prediksi: **{terbaik['Prediksi']}** | "
        f"CER: **{terbaik['CER (%)']}%** | "
        f"Confidence: **{terbaik['Confidence (%)']}%**"
    )

    # Visualisasi seluruh variasi citra
    st.subheader("Visualisasi Setiap Eksperimen")

    cols = st.columns(3)

    for i, (nama, img) in enumerate(gambar_hasil.items()):

        with cols[i % 3]:
            st.markdown(f"**{nama}**")

            st.image(
                img,
                clamp=True,
                use_container_width=True
            )

            baris = df_hasil[
                df_hasil["Eksperimen"] == nama
            ].iloc[0]

            st.write(f"Prediksi: {baris['Prediksi']}")
            st.write(f"CER: {baris['CER (%)']}%")
            st.write(
                f"Confidence: {baris['Confidence (%)']}%"
            )

    # Unduh hasil pengujian
    csv = df_hasil.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Unduh hasil eksperimen CSV",
        data=csv,
        file_name="hasil_eksperimen_ocr.csv",
        mime="text/csv"
    )

    # if st.button("Proses citra dan jalankan OCR", type="primary"):
    #     with st.spinner("Menjalankan prapemrosesan..."):
    #         processed = preprocessing_citra(image_bgr)

    #     reader = load_reader()

    #     with st.spinner("EasyOCR sedang membaca citra..."):
    #         raw_text, raw_conf, raw_details = baca_plat_easyocr(reader, image_bgr)
    #         processed_text, processed_conf, processed_details = baca_plat_easyocr(
    #             reader, processed["ocr_processed"]
    #         )

    #     st.subheader("Hasil pengenalan teks")

    #     col1, col2 = st.columns(2)
    #     with col1:
    #         st.markdown("**Citra asli (baseline)**")
    #         st.metric("Hasil OCR", raw_text if raw_text else "Tidak terbaca")
    #         st.metric("Confidence rata-rata", f"{raw_conf:.2%}")
    #     with col2:
    #         st.markdown("**Citra hasil prapemrosesan**")
    #         st.metric(
    #             "Hasil OCR",
    #             processed_text if processed_text else "Tidak terbaca"
    #         )
    #         st.metric("Confidence rata-rata", f"{processed_conf:.2%}")

    #     st.caption(
    #         "Confidence adalah skor keyakinan yang diberikan EasyOCR, "
    #         "bukan jaminan bahwa teks hasil prediksi benar."
    #     )

    #     st.subheader("Perbandingan citra")
    #     c1, c2, c3 = st.columns(3)
    #     with c1:
    #         st.image(image_rgb, caption="Citra asli", use_container_width=True)
    #     with c2:
    #         st.image(
    #             processed["ocr_processed"],
    #             caption="Grayscale + prapemrosesan",
    #             clamp=True,
    #             use_container_width=True
    #         )
    #     with c3:
    #         st.image(
    #             processed["binary"],
    #             caption="Adaptive threshold",
    #             clamp=True,
    #             use_container_width=True
    #         )

    #     if show_steps:
    #         st.subheader("Tahapan prapemrosesan")
    #         step_cols = st.columns(3)
    #         steps = [
    #             ("Grayscale", processed["gray"]),
    #             ("Bilateral Filter", processed["bilateral"]),
    #             ("CLAHE", processed["clahe"]),
    #             ("Deskew", processed["deskewed"]),
    #             ("Unsharp Mask", processed["sharpened"]),
    #             ("Adaptive Threshold", processed["binary"]),
    #         ]
    #         for index, (label, image) in enumerate(steps):
    #             with step_cols[index % 3]:
    #                 st.image(image, caption=label, clamp=True, use_container_width=True)

    #     with st.expander("Detail deteksi EasyOCR"):
    #         st.write("**Citra asli**")
    #         if raw_details:
    #             st.json([
    #                 {"text": item[1], "confidence": float(item[2])}
    #                 for item in raw_details
    #             ])
    #         else:
    #             st.write("Tidak ada teks yang terdeteksi.")

    #         st.write("**Citra hasil prapemrosesan**")
    #         if processed_details:
    #             st.json([
    #                 {"text": item[1], "confidence": float(item[2])}
    #                 for item in processed_details
    #             ])
    #         else:
    #             st.write("Tidak ada teks yang terdeteksi.")

else:
    st.warning("Silakan unggah gambar plat nomor untuk memulai.")
    st.markdown(
        """
        **Alur aplikasi**
        1. Unggah citra plat nomor.
        2. Sistem melakukan grayscale, bilateral filtering, CLAHE,
           resize, deskew, sharpening, dan adaptive thresholding.
        3. EasyOCR membaca citra asli dan citra hasil prapemrosesan.
        4. Aplikasi menampilkan hasil pengenalan dan confidence.
        """
    )

st.divider()
st.caption("Proyek Pengolahan Citra Digital — OCR Plat Nomor Kendaraan Indonesia")
