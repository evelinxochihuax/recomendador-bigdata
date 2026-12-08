# Recomendador de productos con Spark

Proyecto final de Big Data basado en las reseñas de Amazon Reviews 2023, categoría Software. El sistema genera recomendaciones de 10 productos por usuario mediante Apache Spark.

## Etapas del procesamiento

1. **Ingesta y limpieza:** lectura de reseñas y aplicación del filtro 5-core.
2. **Almacenamiento:** organización de los datos procesados en archivos Parquet y tablas Hive.
3. **Análisis:** consultas con Spark SQL para identificar patrones de valoración y popularidad de productos.
4. **Modelo de recomendación:** implementación de ALS con Spark MLlib y comparación con un modelo basado en popularidad.
5. **Visualización:** presentación de los resultados mediante un dashboard HTML.

Dashboard: [`dashboard/index.html`](dashboard/index.html) (se abre en el navegador, no necesita internet).

![Diagrama de arquitectura](docs/arquitectura.png)

## Datos

Amazon Reviews 2023 (McAuley Lab, UC San Diego): <https://amazon-reviews-2023.github.io/>

De la fila **Software** se descargan los dos archivos y se ponen así, sin descomprimir:

```
data/amazon/reviews/Software.jsonl.gz
data/amazon/meta/meta_Software.jsonl.gz
```

O por terminal:

```bash
mkdir -p data/amazon/reviews data/amazon/meta
BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw
curl -L -o data/amazon/reviews/Software.jsonl.gz   $BASE/review_categories/Software.jsonl.gz
curl -L -o data/amazon/meta/meta_Software.jsonl.gz $BASE/meta_categories/meta_Software.jsonl.gz
```

Si no tienes los archivos, `src/01_generar_datos.py` genera datos sintéticos para probar.

Nota: la categoría "Software" son sobre todo apps de la Amazon Appstore (Candy Crush, Minecraft...)
y programas de PC. Por eso salen juegos y no laptops (esas están en Electronics).

## Requisitos

* Python 3.10 o más nuevo (lo probamos con 3.14)
* Java: PySpark 3.5 funciona con Java 11; PySpark 4 necesita Java 17
* Unos 2 GB libres de disco

## Cómo correrlo (Ubuntu)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export SPARK_LOCAL_IP=127.0.0.1
./run_pipeline.sh amazon --fast
```

`--fast` usa hiperparámetros fijos. Sin `--fast` hace la búsqueda completa y tarda más.

También se puede correr paso por paso:

```bash
python src/01_preparar_amazon.py
python src/02_ingesta_limpieza.py
python src/03_eda.py
python src/04_modelo_als.py --fast
python src/05_dashboard.py
```

Si sale error de memoria: `export SPARK_DRIVER_MEMORY=10g`.

## Resultados

| Dato | Valor |
|---|---|
| Reseñas leídas | 4,880,181 |
| Después del filtro 5-core | 1,276,840 ratings, 146,396 usuarios, 17,591 productos |
| Matriz usuario-producto | 99.95 % vacía |
| Tamaño | 534 MB (archivos originales) → 34.8 MB en Parquet |
| ALS implícito | Precision@10 0.028, Recall@10 0.153, NDCG@10 0.099 |
| Más populares (baseline) | Precision@10 0.013, Recall@10 0.073, NDCG@10 0.044 |
| ALS explícito | RMSE 1.377 (la media global da 1.347) |

El ALS implícito recomienda más del doble de bien que solo recomendar los más populares.
El ALS explícito (predecir las estrellas) no le gana a la media, porque casi todos ponen 5 estrellas.

Capturas del dashboard en [`docs/img/`](docs/img).

![Modelo](docs/img/5_modelo.png)

## Estructura

```
├── run_pipeline.sh          corre todo
├── requirements.txt
├── src/
│   ├── common.py            rutas y SparkSession
│   ├── 01_preparar_amazon.py
│   ├── 01_generar_datos.py  (opcional, datos sintéticos)
│   ├── 02_ingesta_limpieza.py
│   ├── 03_eda.py
│   ├── 04_modelo_als.py
│   └── 05_dashboard.py
├── dashboard/               template.html e index.html
├── scripts/                 diagrama de arquitectura
├── docs/                    diagrama y capturas
└── data/                    no se sube (se crea al correr)
```

## Equipo

Licenciatura en Ciencia de Datos

* Sebastian Serrano Reyes
* Lisset Ontiveros Cervantes
* Evelin Xochihua Xochitototl
