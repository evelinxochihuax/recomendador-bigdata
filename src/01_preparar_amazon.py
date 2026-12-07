# Paso 1: leer las reseñas de Amazon Reviews 2023 (data/amazon/)
# - solo lee usuario, producto, rating y fecha
# - filtro 5-core (usuarios y productos con al menos 5 ratings)
# - cambia los ids de texto a numeros porque ALS los pide asi
# - agrega nombre, precio, seccion e imagen desde el meta
import argparse
import json
import shutil

from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

from common import ANALYTICS, DATA, RAW, ensure_dirs, get_spark

AMAZON = DATA / "amazon"
TMP = DATA / "tmp_ingesta"   # temporal, se borra al final
HELP = ("No encontré datos en data/amazon/. Coloca p.ej. Software.jsonl.gz en data/amazon/reviews/ "
        "(y opcionalmente meta_Software.jsonl.gz en data/amazon/meta/). Ver README.")


def file_category():
    # la categoria sale del nombre del archivo
    return F.regexp_replace(
        F.regexp_extract(F.input_file_name(), r"([^/\\]+?)\.(csv|jsonl|json)(\.gz)?$", 1), "_", " ")


def files_in(sub, patterns):
    folder = AMAZON / sub
    if not folder.exists():
        return []
    return sorted({str(p) for pat in patterns for p in folder.glob(pat)})


def read_reviews(spark, files):
    schema = T.StructType([
        T.StructField("user_id", T.StringType()),
        T.StructField("parent_asin", T.StringType()),
        T.StructField("rating", T.DoubleType()),
        T.StructField("timestamp", T.LongType()),
    ])
    return spark.read.schema(schema).json(files).withColumn("category", file_category())


def read_rating_csv(spark, files):
    df = spark.read.option("header", True).csv(files)
    if not {"user_id", "parent_asin", "rating", "timestamp"}.issubset(df.columns):
        df = spark.read.csv(files).toDF("user_id", "parent_asin", "rating", "timestamp")
    return df.select("user_id", "parent_asin", F.col("rating").cast("double"),
                     F.col("timestamp").cast("long")).withColumn("category", file_category())


def materialize(df, name):
    # guarda en parquet y lo vuelve a leer, sin esto el k-core daba OutOfMemory
    path = str(TMP / name)
    df.write.mode("overwrite").parquet(path)
    return df.sparkSession.read.parquet(path)


def kcore(df, k, max_iter=20):
    # se repite hasta que ya no cambie el numero de ratings
    df = materialize(df, "kcore_0")
    n = df.count()
    for i in range(1, max_iter + 1):
        good_users = df.groupBy("user_key").count().filter(F.col("count") >= k).select("user_key")
        good_items = df.groupBy("parent_asin").count().filter(F.col("count") >= k).select("parent_asin")
        new = (df.join(good_items, "parent_asin", "left_semi")
                 .join(good_users, "user_key", "left_semi"))
        df = materialize(new, f"kcore_{i}")
        m = df.count()
        print(f"  k-core iteración {i}: {n:,} -> {m:,} ratings", flush=True)
        if m == n:
            break
        n = m
    return df


def with_index(df, key, new_col):
    # id numerico 0,1,2... (sin RDD porque fallaba en python 3.14)
    w = Window.orderBy(key)
    return (df.select(key).distinct()
              .withColumn(new_col, (F.row_number().over(w) - 1).cast("long")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kcore", type=int, default=5, help="mínimo de ratings por usuario y producto (0 = sin filtro)")
    ap.add_argument("--max-ratings", type=int, help="limita el número de ratings (muestra aleatoria)")
    args = ap.parse_args()

    review_files = files_in("reviews", ["*.jsonl", "*.jsonl.gz", "*.json", "*.json.gz"])
    csv_files = files_in("ratings", ["*.csv", "*.csv.gz"])
    if not review_files and not csv_files:
        raise SystemExit(HELP)

    ensure_dirs()
    spark = get_spark("01-preparar-amazon", hive=False)
    parts = []
    if review_files:
        print("Reseñas:", ", ".join(p.rsplit("/", 1)[-1] for p in review_files))
        parts.append(read_reviews(spark, review_files))
    if csv_files:
        print("Ratings CSV:", ", ".join(p.rsplit("/", 1)[-1] for p in csv_files))
        parts.append(read_rating_csv(spark, csv_files))
    raw = parts[0] if len(parts) == 1 else parts[0].unionByName(parts[1])

    stats = {}
    # el gzip se lee en un solo nucleo, por eso el repartition
    raw = (raw.select(F.col("user_id").alias("user_key"), "parent_asin", "rating",
                      # la fecha viene en milisegundos
                      F.when(F.col("timestamp") > 100_000_000_000, (F.col("timestamp") / 1000).cast("long"))
                       .otherwise(F.col("timestamp")).alias("ts"),
                      "category")
           .repartition(64))
    shutil.rmtree(TMP, ignore_errors=True)
    raw = materialize(raw, "leidos")
    stats["ratings_leidos"] = raw.count()
    print(f"Ratings leídos: {stats['ratings_leidos']:,}", flush=True)

    # quitar nulos (la limpieza completa es en el paso 2)
    valid = raw.dropna(subset=["user_key", "parent_asin", "rating", "ts"])
    # si hay repetidas se queda la mas reciente
    w = Window.partitionBy("user_key", "parent_asin").orderBy(F.desc("ts"))
    valid = valid.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")
    if args.max_ratings:
        total = valid.count()
        if total > args.max_ratings:
            valid = valid.sample(fraction=args.max_ratings / total, seed=42)
    if args.kcore and args.kcore > 1:
        print(f"Aplicando filtro {args.kcore}-core...")
        valid = kcore(valid, args.kcore)
    else:
        valid = materialize(valid, "validos")
    ratings = valid
    stats["ratings_tras_kcore"] = ratings.count()
    stats["kcore"] = args.kcore
    if stats["ratings_tras_kcore"] == 0:
        raise SystemExit("El filtro k-core dejó 0 ratings: prueba con --kcore 3 o agrega más categorías.")

    user_idx = with_index(ratings, "user_key", "user_id").cache()
    item_idx = with_index(ratings, "parent_asin", "item_id").cache()

    # categoria de cada producto
    item_cat = (ratings.groupBy("parent_asin", "category").count()
                .withColumn("rk", F.row_number().over(Window.partitionBy("parent_asin").orderBy(F.desc("count"))))
                .filter("rk = 1").select("parent_asin", "category"))
    products = item_idx.join(item_cat, "parent_asin")

    meta_files = files_in("meta", ["*.jsonl", "*.jsonl.gz", "*.json", "*.json.gz"])
    if meta_files:
        print("Metadatos:", ", ".join(p.rsplit("/", 1)[-1] for p in meta_files))
        meta_schema = T.StructType([
            T.StructField("parent_asin", T.StringType()),
            T.StructField("title", T.StringType()),
            T.StructField("price", T.StringType()),
            T.StructField("main_category", T.StringType()),
            T.StructField("categories", T.ArrayType(T.StringType())),
            T.StructField("images", T.ArrayType(T.StructType([
                T.StructField("thumb", T.StringType()),
                T.StructField("large", T.StringType()),
            ]))),
        ])
        meta = (spark.read.schema(meta_schema).json(meta_files)
                .select("parent_asin", "title",
                        F.regexp_replace("price", r"[^0-9.]", "").cast("double").alias("price"),
                        # subcategoria, o la seccion principal si no hay
                        F.coalesce(F.when(F.size("categories") >= 2, F.element_at("categories", 2)),
                                   F.col("main_category")).alias("subcat"),
                        # primera imagen del producto
                        F.when(F.size("images") >= 1,
                               F.coalesce(F.element_at("images", 1)["large"],
                                          F.element_at("images", 1)["thumb"])).alias("image_url"))
                .dropDuplicates(["parent_asin"]))
        products = products.join(meta, "parent_asin", "left")
    else:
        print("Sin metadatos (opcional): los productos se mostrarán con su ASIN.")
        products = products.select("*", F.lit(None).cast("string").alias("title"),
                                   F.lit(None).cast("double").alias("price"),
                                   F.lit(None).cast("string").alias("subcat"),
                                   F.lit(None).cast("string").alias("image_url"))
    products = products.select(
        "item_id",
        F.coalesce(F.substring(F.trim("title"), 1, 90), F.col("parent_asin")).alias("product_name"),
        F.coalesce(F.nullif(F.trim("subcat"), F.lit("")), F.col("category")).alias("category"),
        "price", "parent_asin", "image_url")

    out_ratings = (ratings.join(user_idx, "user_key").join(item_idx, "parent_asin")
                   .select("user_id", "item_id",
                           F.round("rating").cast("int").alias("rating"),
                           F.from_unixtime("ts", "yyyy-MM-dd HH:mm:ss").alias("review_time")))
    users = user_idx.select("user_id", "user_key",
                            F.lit(None).cast("string").alias("country"),
                            F.lit(None).cast("int").alias("age"),
                            F.lit(None).cast("date").alias("signup_date"))

    for sub in ("products", "users", "ratings"):
        shutil.rmtree(RAW / sub, ignore_errors=True)
    products.write.mode("overwrite").json(str(RAW / "products"))
    users.write.mode("overwrite").option("header", True).csv(str(RAW / "users"))
    out_ratings.repartition(32).write.mode("overwrite").option("header", True).csv(str(RAW / "ratings"))

    stats["usuarios"] = user_idx.count()
    stats["productos"] = item_idx.count()
    stats["fuente"] = "Amazon Reviews 2023: " + ", ".join(
        p.rsplit("/", 1)[-1] for p in review_files + csv_files)
    (ANALYTICS / "ingesta_amazon.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print("OK.", json.dumps(stats, ensure_ascii=False))
    spark.stop()
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
