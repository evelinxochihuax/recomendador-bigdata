#!/usr/bin/env bash
# uso: ./run_pipeline.sh               datos de amazon
#      ./run_pipeline.sh amazon --fast  sin busqueda de hiperparametros (mas rapido)
#      ./run_pipeline.sh small          datos sinteticos (small, medium o large)
set -euo pipefail
cd "$(dirname "$0")"

DATOS="${1:-amazon}"
FAST="${2:-}"
PY="${PYTHON:-python}"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"

if [ "$DATOS" = "amazon" ]; then
  echo "== 1/5 Ingesta de Amazon"
  $PY src/01_preparar_amazon.py
else
  echo "== 1/5 Generando datos ($DATOS)"
  $PY src/01_generar_datos.py --scale "$DATOS"
fi
echo "== 2/5 Limpieza y Parquet/Hive"
$PY src/02_ingesta_limpieza.py
echo "== 3/5 EDA con Spark SQL"
$PY src/03_eda.py
echo "== 4/5 Modelo ALS"
$PY src/04_modelo_als.py $FAST
echo "== 5/5 Dashboard"
$PY src/05_dashboard.py
echo "Listo, abre dashboard/index.html"
