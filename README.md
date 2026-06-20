# Spatial Filter Calculator

Aplikasi Streamlit untuk mengerjakan lembar **CLO 2-CB Exercise Spatial Filter**.
Preset citra 8 x 8 dan kernel mengikuti PDF soal. Pengguna dapat mengedit setiap
nilai, memilih aturan batas dan pembulatan, melihat enam hasil filter, memeriksa
perhitungan satu piksel, serta mengunduh hasil sebagai CSV/ZIP.

## Menjalankan aplikasi

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Menjalankan pengujian

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

## Catatan perhitungan

- Box filter menggunakan kernel 3 x 3 dengan semua bobot `1/9`.
- Weighted average menggunakan bobot `[[1,2,1],[2,4,2],[1,2,1]] / 16`.
- Median, max, dan min menggunakan area 3 x 3.
- Konvolusi benar-benar memutar kernel 180 derajat sebelum perhitungan. Mask
  bawaan soal simetris sehingga hasilnya tetap sama jika dianggap korelasi.
- PDF tidak menetapkan padding dan pembulatan. Karena itu keduanya disediakan
  sebagai pengaturan eksplisit; pilihan awalnya zero padding tanpa pembulatan.
