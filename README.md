# K-Means GPS Trajectories

Project ini membuat model K-Means Clustering menggunakan dataset GPS Trajectories dari file `go_track_tracks.csv`.

## Deskripsi Dataset

Dataset berisi data perjalanan GPS, seperti `distance`, `speed`, `time`, rating, serta beberapa atribut lain. Pada project ini, fitur utama yang digunakan untuk clustering adalah:

- `distance`
- `speed`

## Tujuan Clustering

Tujuan clustering adalah mengelompokkan data perjalanan berdasarkan pola jarak tempuh dan kecepatan. Model yang digunakan adalah K-Means dengan jumlah cluster awal sebanyak 3.

## Struktur Folder

```text
kmeans-gps-trajectories/
├── data/
│   └── go_track_tracks.csv
├── output/
│   ├── figures/
│   └── reports/
├── src/
│   └── main.py
├── requirements.txt
└── README.md
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Cara Menjalankan Script

Jalankan perintah berikut dari root project:

```bash
python src/main.py
```

Jika command `python` tidak tersedia di komputer Anda, gunakan:

```bash
python3 src/main.py
```

## Output yang Dihasilkan

File laporan:

- `output/reports/dataset_info.txt`
- `output/reports/preprocessed_data.csv`
- `output/reports/scaled_data.csv`
- `output/reports/clustered_data.csv`
- `output/reports/evaluation_report.txt`
- `output/reports/cluster_summary.csv`

File visualisasi:

- `output/figures/01_raw_scatter_distance_speed.png`
- `output/figures/02_cluster_result_distance_speed.png`
- `output/figures/03_elbow_method.png`

## Catatan

K-Means adalah metode clustering atau unsupervised learning, bukan klasifikasi. Karena tidak ada label target asli, metrik seperti accuracy, precision, recall, dan F1-score tidak digunakan secara langsung. Evaluasi yang digunakan adalah Inertia, Silhouette Score, Davies-Bouldin Score, dan Calinski-Harabasz Score.
