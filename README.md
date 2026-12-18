# OCR Plat Nomor Indonesia - Streamlit

## 1. Persyaratan
- Python 3.10 atau 3.11 direkomendasikan.
- Koneksi internet saat instalasi pertama karena EasyOCR perlu mengunduh model pretrained.
- Komputer dengan RAM memadai. CPU dapat digunakan; GPU bersifat opsional.

## 2. Instalasi lokal (Windows)
Buka terminal pada folder proyek, lalu jalankan:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Menjalankan aplikasi

```bash
streamlit run app.py
```

Streamlit akan membuka alamat lokal, biasanya http://localhost:8501.

## 4. Catatan metodologi
- EasyOCR membaca citra asli dan citra hasil prapemrosesan secara langsung.
- CNN `PlateCharCNN` dari notebook tidak digunakan dalam aplikasi ini.
- Ekstraksi fitur tetap dilakukan secara internal oleh model EasyOCR.
- Segmentasi contour manual dari notebook tidak menjadi input EasyOCR.
- Confidence EasyOCR bukan metrik akurasi. Untuk mengukur akurasi penelitian, gunakan dataset berlabel dan hitung Exact Plate Accuracy, Character Accuracy, dan CER.

## 5. Deploy ke Streamlit Community Cloud
1. Upload folder proyek ini ke repository GitHub.
2. Buka https://share.streamlit.io/ dan login menggunakan GitHub.
3. Pilih repository, branch, dan file utama `app.py`.
4. Deploy aplikasi.
5. Tunggu proses instalasi dependensi dan pengunduhan model EasyOCR selesai.

Untuk repository publik, jangan memasukkan data pribadi atau dataset yang memiliki batasan distribusi. Aplikasi inference ini tidak membutuhkan `label.csv` atau seluruh dataset untuk menerima satu gambar unggahan.
