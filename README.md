# Solusi Numerik — Bab 11
**Matriks Khusus & Metode Penyelesaian Iteratif**

---

> Referensi: Chapra, S.C. & Canale, R.P. — *Numerical Methods for Engineers*, Edisi 6
> Tools: NumPy · SciPy · Matplotlib · SymPy

---

## 📌 Identitas

| | |
|:--|:--|
| Nama | **ABDUL AZIZ** |
| NIM | F5512520060 |
| Kelas | TI B |
| Semester | 2 |
| Mata Kuliah | Metode Numerik |
| Universitas | Teknik — Universitas Tadulako |

---

## ⚡ Memulai

```bash
# Install semua library yang dibutuhkan
pip install -r requirements.txt

# Jalankan program
python soln11_01.py
```

---

## 📂 File Program

Semua 28 program menggunakan prefix **`soln11_`** (dari *solution*).

#### Thomas Algorithm
| File | Isi |
|------|-----|
| soln11_01.py | Thomas Algorithm — sistem tridiagonal 3×3 |
| soln11_03.py | Thomas Algorithm — skema Crank-Nicolson |
| soln11_24.py | Program Thomas Algorithm lengkap |

#### Cholesky Decomposition
| File | Isi |
|------|-----|
| soln11_04.py | Verifikasi A = L·Lᵀ |
| soln11_05.py | Cholesky + penyelesaian sistem |
| soln11_06.py | Cholesky manual langkah per langkah |
| soln11_07.py | Cholesky matriks diagonal |
| soln11_25.py | Program Cholesky lengkap |

#### Invers & Analisis Matriks
| File | Isi |
|------|-----|
| soln11_02.py | Invers matriks via LU decomposition |
| soln11_16.py | Solusi + invers + condition number |
| soln11_19.py | Condition number matriks Hilbert 10×10 |
| soln11_20.py | Condition number matriks Vandermonde 6×6 |
| soln11_21.py | Augmented matrix [A\|I] |

#### Gauss-Seidel & Jacobi
| File | Isi |
|------|-----|
| soln11_08.py | Gauss-Seidel + overrelaxation λ=1.2 |
| soln11_09.py | Gauss-Seidel reaktor kimia εs=5% |
| soln11_10.py | Jacobi iteration |
| soln11_11.py | Gauss-Seidel toleransi εs=5% |
| soln11_12.py | Underrelaxation λ=0.95 |
| soln11_13.py | Overrelaxation λ=1.2 |
| soln11_14.py | Analisis geometris (deskriptif) |
| soln11_15.py | Uji konvergensi 3 set persamaan |
| soln11_26.py | Program Gauss-Seidel + SOR |

#### Aplikasi & Lainnya
| File | Isi |
|------|-----|
| soln11_17.py | Sistem nonlinear — scipy fsolve |
| soln11_18.py | Optimasi produksi elektronik |
| soln11_22.py | Setup & solve sistem linear |
| soln11_23.py | Plot operasi Thomas vs Gauss |
| soln11_27.py | ODE → sistem linear (profil konsentrasi) |
| soln11_28.py | Pentadiagonal solver |

---

## 📖 Konsep Kunci

**Thomas Algorithm** — Eliminasi Gauss khusus tridiagonal, O(n). Dua fase: eliminasi maju + substitusi mundur.

**Cholesky** — Faktorisasi A = L·Lᵀ untuk matriks simetris positif definit. Lebih efisien dari LU biasa.

**Gauss-Seidel** — Metode iteratif yang langsung memakai nilai terbaru setiap langkah. Konvergen jika matriks diagonal dominant.

**Jacobi** — Semua variabel diperbarui serentak dari nilai iterasi sebelumnya. Lebih lambat tapi mudah diparalelkan.

**SOR** — `x_baru = λ·x_GS + (1−λ)·x_lama`. λ>1 percepat, λ<1 stabilkan.

**Condition Number** — `cond(A) = ‖A‖·‖A⁻¹‖`. Makin besar = makin rentan terhadap error numerik.

---

*Python 3.x — NumPy · SciPy · Matplotlib*
