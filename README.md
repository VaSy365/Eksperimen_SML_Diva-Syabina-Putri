# Eksperimen SML - Diva Syabina Putri

Repositori ini berisi tahapan eksperimen dan otomatisasi preprocessing data untuk submission kelas **Membangun Sistem Machine Learning (MSML)** Dicoding.

## Struktur Direktori
- `telco_churn_raw/`: Dataset mentah (`Telco-Customer-Churn.csv`).
- `preprocessing/Eksperimen_Diva-Syabina-Putri.ipynb`: Notebook eksperimen (Data Loading, EDA, Preprocessing) sesuai template MSML.
- `preprocessing/automate_Diva-Syabina-Putri.py`: Script Python otomatis hasil konversi proses eksperimen.
- `preprocessing/telco_churn_preprocessing/`: Output dataset yang sudah bersih dan siap dilatih (`train_data.csv`, `test_data.csv`, `telco_churn_preprocessed.csv`).
- `.github/workflows/preprocessing.yml`: GitHub Actions workflow untuk menjalankan preprocessing otomatis dan mengunggah/commit dataset hasil preprocessing.

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
python preprocessing/automate_Diva-Syabina-Putri.py
```
