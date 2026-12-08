# Kalkulator Turunan dan Pemeriksaan Diferensiabilitas Fungsi (Kasus D)

Aplikasi web interaktif berbasis **Streamlit**, **Python**, dan **SymPy** untuk menghitung turunan pertama fungsi polinomial (derajat $\le 2$) serta memeriksa kekontinuan dan diferensiabilitas fungsi potongan.

## Fitur Utama

1. **Tab 1 — Kalkulator Turunan Pertama ($f'(x)$)**
   - Parsing aman berbasis `sympy.parsing.sympy_parser.parse_expr` (tanpa eksekusi kode arbitrer), mendukung perkalian implisit (`4x^2`) dan operator pangkat (`^`).
   - Deteksi otomatis aturan turunan:
     - **Aturan Pangkat**: polinomial tunggal derajat $\le 2$ (dengan ekstraksi koefisien `Poly.all_coeffs()`).
     - **Aturan Hasil Kali**: hasil kali dua polinomial derajat $\le 2$.
     - **Aturan Hasil Bagi**: hasil bagi dua polinomial derajat $\le 2$, lengkap dengan validasi penyebut nol dan peringatan domain pembuat nol penyebut.
   - 3 tombol preset kasus uji wajib 1-klik.

2. **Tab 2 — Pemeriksaan Diferensiabilitas Fungsi Potongan**
   - Input dua cabang polinomial ($x < a$ dan $x \ge a$) serta titik sambung $x = a$.
   - Menampilkan notasi `\begin{cases} ... \end{cases}`, nilai fungsi $f(a)$, limit kiri & kanan beserta status kekontinuan, turunan kiri & kanan beserta langkah penurunannya, dan kesimpulan diferensiabilitas.
   - 2 tombol preset kasus uji wajib 1-klik (kasus diferensiabel dan tidak diferensiabel di $x = 1$).

## Cara Instalasi

Pastikan Python 3.9+ telah terpasang, lalu jalankan perintah berikut di direktori proyek:

```bash
pip install -r requirements.txt
```

## Cara Menjalankan Aplikasi

```bash
streamlit run app.py
```

Setelah dijalankan, Streamlit akan membuka antarmuka aplikasi secara otomatis di browser lokal (biasanya pada `http://localhost:8501`).
