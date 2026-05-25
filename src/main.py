import os
from pathlib import Path
from io import StringIO
from tempfile import gettempdir

# Pengaturan ini membantu script berjalan rapi pada environment lokal/headless.
CACHE_DIR = Path(gettempdir()) / "kmeans_gps_matplotlib_cache"
MPL_CONFIG_DIR = CACHE_DIR / "matplotlib"
XDG_CACHE_DIR = CACHE_DIR / "xdg"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
XDG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
(XDG_CACHE_DIR / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_DIR.resolve()))
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


DATA_PATH = Path("data/go_track_tracks.csv")
FIGURES_DIR = Path("output/figures")
REPORTS_DIR = Path("output/reports")


def prepare_folders():
    Path("data").mkdir(exist_ok=True)
    Path("src").mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def save_dataset_info(df):
    buffer = StringIO()
    df.info(buf=buffer)

    report = []
    report.append("INFORMASI DATASET GPS TRAJECTORIES\n")
    report.append("5 data pertama:\n")
    report.append(df.head().to_string())
    report.append("\n\nInfo dataset:\n")
    report.append(buffer.getvalue())
    report.append(f"\nJumlah baris dan kolom: {df.shape[0]} baris, {df.shape[1]} kolom\n")
    report.append("\nNama kolom:\n")
    report.append(", ".join(df.columns))
    report.append("\n\nJumlah missing value per kolom:\n")
    report.append(df.isnull().sum().to_string())

    (REPORTS_DIR / "dataset_info.txt").write_text("\n".join(report), encoding="utf-8")


def main():
    prepare_folders()
    sns.set_theme(style="whitegrid")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "File dataset tidak ditemukan. Pastikan file tersedia di: data/go_track_tracks.csv"
        )

    print("Load dataset")
    baca = pd.read_csv("data/go_track_tracks.csv")

    print("\n5 data pertama:")
    print(baca.head())

    print("\nInfo dataset:")
    baca.info()

    print(f"\nJumlah baris dan kolom: {baca.shape[0]} baris, {baca.shape[1]} kolom")
    print("\nNama kolom:")
    print(list(baca.columns))

    print("\nJumlah missing value per kolom:")
    print(baca.isnull().sum())

    save_dataset_info(baca)

    if "linha" in baca.columns:
        baca = baca.drop(["linha"], axis=1)
        print("\nKolom 'linha' berhasil dihapus.")
    else:
        print("\nKolom 'linha' tidak tersedia, proses dilanjutkan.")

    fitur = ["distance", "speed"]
    missing_columns = [kolom for kolom in fitur if kolom not in baca.columns]
    if missing_columns:
        raise ValueError(
            "Kolom untuk clustering tidak lengkap. "
            f"Kolom yang hilang: {missing_columns}. "
            f"Kolom yang tersedia: {list(baca.columns)}"
        )

    baca[fitur] = baca[fitur].apply(pd.to_numeric, errors="coerce")
    jumlah_awal = len(baca)
    baca = baca.dropna(subset=fitur).copy()
    jumlah_dihapus = jumlah_awal - len(baca)
    print(f"\nJumlah baris yang dihapus karena NaN pada distance/speed: {jumlah_dihapus}")

    baca_x = baca[["distance", "speed"]]
    baca_x.to_csv(REPORTS_DIR / "preprocessed_data.csv", index=False)

    plt.figure(figsize=(8, 6))
    plt.scatter(
        baca_x["distance"],
        baca_x["speed"],
        c="red",
        marker="o",
        alpha=0.5,
        s=20,
    )
    plt.title("Sebaran Awal Data Distance dan Speed")
    plt.xlabel("Distance")
    plt.ylabel("Speed")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_raw_scatter_distance_speed.png", dpi=300)
    plt.close()

    x_array = np.array(baca_x)
    print("\nContoh data dalam bentuk array:")
    print(x_array[:5])

    scaler = MinMaxScaler()
    x_scaled = scaler.fit_transform(x_array)

    scaled_df = pd.DataFrame(x_scaled, columns=["distance_scaled", "speed_scaled"])
    scaled_df.to_csv(REPORTS_DIR / "scaled_data.csv", index=False)

    # Model dilatih menggunakan data hasil normalisasi, bukan dataframe penuh.
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(x_scaled)

    baca["kluster"] = kmeans.labels_
    baca.to_csv(REPORTS_DIR / "clustered_data.csv", index=False)

    # Evaluasi clustering tidak memakai accuracy/precision/recall/F1 karena tidak ada label target asli.
    inertia = kmeans.inertia_
    silhouette = silhouette_score(x_scaled, kmeans.labels_)
    davies_bouldin = davies_bouldin_score(x_scaled, kmeans.labels_)
    calinski_harabasz = calinski_harabasz_score(x_scaled, kmeans.labels_)

    evaluation_report = f"""EVALUASI CLUSTERING K-MEANS

K-Means adalah metode unsupervised learning.
Accuracy, Precision, Recall, dan F1-score tidak digunakan langsung karena tidak ada label target asli.
Silhouette Score digunakan untuk mengukur kualitas pemisahan cluster.
Inertia menunjukkan total jarak data terhadap centroid cluster.

Jumlah cluster: 3
Inertia: {inertia:.6f}
Silhouette Score: {silhouette:.6f}
Davies-Bouldin Score: {davies_bouldin:.6f}
Calinski-Harabasz Score: {calinski_harabasz:.6f}
"""
    (REPORTS_DIR / "evaluation_report.txt").write_text(evaluation_report, encoding="utf-8")

    cluster_summary = baca.groupby("kluster").agg(
        jumlah_data=("kluster", "count"),
        rata_rata_distance=("distance", "mean"),
        rata_rata_speed=("speed", "mean"),
        minimum_distance=("distance", "min"),
        maksimum_distance=("distance", "max"),
        minimum_speed=("speed", "min"),
        maksimum_speed=("speed", "max"),
    )
    cluster_summary.to_csv(REPORTS_DIR / "cluster_summary.csv")

    # Centroid dikembalikan ke skala asli agar sesuai dengan plot distance dan speed.
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        baca["distance"],
        baca["speed"],
        c=baca["kluster"],
        cmap="viridis",
        alpha=0.7,
        s=30,
    )
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="red",
        marker="X",
        s=200,
        label="Centroid",
        edgecolors="black",
    )
    plt.title("Hasil Cluster K-Means Distance dan Speed")
    plt.xlabel("Distance")
    plt.ylabel("Speed")
    plt.colorbar(scatter, label="Kluster")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_cluster_result_distance_speed.png", dpi=300)
    plt.close()

    inertia_values = []
    k_values = range(1, 11)
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(x_scaled)
        inertia_values.append(model.inertia_)

    plt.figure(figsize=(8, 6))
    plt.plot(k_values, inertia_values, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Jumlah Cluster (k)")
    plt.ylabel("Inertia")
    plt.xticks(list(k_values))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_elbow_method.png", dpi=300)
    plt.close()

    print("\nEvaluasi clustering:")
    print(f"Inertia: {inertia:.6f}")
    print(f"Silhouette Score: {silhouette:.6f}")
    print(f"Davies-Bouldin Score: {davies_bouldin:.6f}")
    print(f"Calinski-Harabasz Score: {calinski_harabasz:.6f}")

    print("\nRingkasan cluster:")
    print(cluster_summary)

    print("\nProses selesai. Semua output tersimpan di folder output/.")


if __name__ == "__main__":
    main()
