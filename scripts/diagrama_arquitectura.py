from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "docs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#666666"

fig, ax = plt.subplots(figsize=(15, 7.2))
ax.set_xlim(0, 150)
ax.set_ylim(0, 72)
ax.axis("off")


def box(x, y, w, h, title, lines, color, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                linewidth=2, edgecolor=color, facecolor=fill))
    ax.text(x + w / 2, y + h - 3, title, ha="center", va="top", fontsize=11.5, weight="bold", color="#191919")
    ax.text(x + w / 2, y + h - 7.2, "\n".join(lines), ha="center", va="top", fontsize=8.8, color="#333333",
            linespacing=1.3)


def arrow(x1, y1, x2, y2, label=None, color=GRAY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                                 linewidth=1.8, color=color))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.6, label, ha="center", fontsize=8.5, color=GRAY)


def zone(x, y, w, h, label, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                                linewidth=1.2, edgecolor=color, facecolor=color, alpha=0.06, linestyle="--"))
    ax.text(x + 1, y + h - 1.2, label, fontsize=9.5, color=color, weight="bold", va="top")


ax.text(75, 70.5, "Arquitectura del recomendador de productos (pipeline Big Data por lotes)",
        ha="center", va="top", fontsize=14, weight="bold", color="#191919")

zone(1, 6, 27, 58, "1. FUENTES / INGESTA", ORANGE)
zone(31, 6, 37, 58, "2. ALMACENAMIENTO (data lake)", BLUE)
zone(71, 6, 45, 58, "3. PROCESAMIENTO Y MODELO (Apache Spark)", AQUA)
zone(119, 6, 30, 58, "4. CONSUMO", VIOLET)

box(3, 40, 23, 19, "Amazon Reviews 2023", ["McAuley Lab, UCSD", "Software.jsonl.gz", "(4,9 M reseñas)", "meta_Software.jsonl.gz"], ORANGE)
box(3, 10, 23, 23, "01_preparar_amazon", ["esquema de 4 columnas", "dedup + filtro 5-core", "IDs texto → enteros", "nombres y precios", "desde meta"], ORANGE)
arrow(14.5, 40, 14.5, 33.6)

box(33, 42, 33, 16, "Zona RAW", ["data/raw/", "archivos tal como llegan", "(HDFS / S3 en producción)"], BLUE)
box(33, 9, 33, 27, "Zona CURATED + Hive", ["Parquet + Snappy", "ratings particionado year/month", "Metastore Hive: BD retail", "tablas: ratings, products,", "users, recommendations"], BLUE)
arrow(26, 22, 33, 48, "escritura")

box(73, 44, 41, 16, "Ingesta y limpieza", ["02_ingesta_limpieza.py · DataFrames", "esquemas explícitos, nulos, rangos,", "integridad referencial, duplicados"], AQUA)
box(73, 25, 19.5, 15, "EDA", ["03_eda.py", "Spark SQL", "agregados"], AQUA)
box(94.5, 25, 19.5, 15, "Spark MLlib", ["04_modelo_als.py", "ALS explícito", "ALS implícito"], AQUA)
box(73, 6.5, 41, 15, "Evaluación", ["split 80/20 + validación 10 %", "RMSE, MAE · P/R/NDCG/MAP@10", "vs. líneas base"], AQUA)
arrow(66, 52, 73, 52, "lee raw")
arrow(73, 46, 66, 33, "Parquet")
arrow(66, 27, 73, 30, "tablas")
arrow(92.5, 32.5, 94.5, 32.5)
arrow(104, 25, 104, 21.9)
arrow(73, 12, 66, 14, "top-10")

box(121, 38, 26, 21, "Dashboard", ["05_dashboard.py", "HTML autocontenido:", "KPIs, EDA, métricas,", "buscador de cliente"], VIOLET)
box(121, 9, 26, 24, "Salidas", ["analytics/*.json", "(EDA, calidad, métricas)", "models/ (ALS guardados)", "retail.recommendations", "→ API / app web"], VIOLET)
arrow(114, 32.5, 121, 46, "resultados")
arrow(114, 14, 121, 20)

ax.text(75, 1.5, "Orquestación: run_pipeline.sh (local[*]). Para clúster: SPARK_MASTER=yarn / spark://… y rutas en HDFS o S3, sin cambiar el código.",
        ha="center", fontsize=9, color=GRAY)

for ext in ("png", "svg"):
    fig.savefig(OUT / f"arquitectura.{ext}", dpi=160, bbox_inches="tight", facecolor="white")
print("Diagrama guardado en", OUT)
