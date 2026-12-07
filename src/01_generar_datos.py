# Paso opcional: genera datos sinteticos si no se tienen los de Amazon
# uso: python src/01_generar_datos.py 
import argparse
import shutil

from pyspark.sql import functions as F

from common import ANALYTICS, RAW, ensure_dirs, get_spark

SCALES = {
    #usuarios  productos  ratings
    "small": (20_000, 5_000, 500_000),
    "medium": (200_000, 30_000, 5_000_000),
    "large": (1_000_000, 100_000, 30_000_000),
}

CATEGORIES = [
    "Electrónica", "Hogar", "Deportes", "Libros", "Moda",
    "Belleza", "Juguetes", "Videojuegos", "Alimentos", "Mascotas",
]
N_CAT = len(CATEGORIES)
K = 8
SEED = 42


def latent(prefix: str, id_col: str, scale: float):
    cols = []
    for j in range(K):
        # aproximacion a normal
        u = sum(
            (F.abs(F.hash(F.col(id_col), F.lit(f"{prefix}{j}_{r}"))) % 10000) / 10000.0
            for r in range(3)
        )
        cols.append(((u - 1.5) / 0.5 * scale).alias(f"{prefix}{j}"))
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=SCALES, default="medium")
    ap.add_argument("--users", type=int)
    ap.add_argument("--items", type=int)
    ap.add_argument("--ratings", type=int)
    args = ap.parse_args()
    n_users, n_items, n_ratings = SCALES[args.scale]
    n_users = args.users or n_users
    n_items = args.items or n_items
    n_ratings = args.ratings or n_ratings

    ensure_dirs()
    spark = get_spark("01-generar-datos", hive=False)
    print(f"Generando {n_users:,} usuarios, {n_items:,} productos, {n_ratings:,} ratings")

    # productos
    cat_map = F.create_map(*[x for i, c in enumerate(CATEGORIES) for x in (F.lit(i), F.lit(c))])
    items = (
        spark.range(n_items).withColumnRenamed("id", "item_id")
        .withColumn("cat_id", (F.col("item_id") % N_CAT).cast("int"))
        .withColumn("category", cat_map[F.col("cat_id")])
        # ids bajos = mas populares
        .withColumn("rank_in_cat", (F.col("item_id") / N_CAT).cast("long"))
        .withColumn("price", F.round(F.exp(F.randn(SEED) * 0.8 + 3.3), 2))
        .withColumn("item_bias", F.randn(SEED + 1) * 0.35)
        .withColumn("product_name", F.concat(F.col("category"), F.lit(" #"), F.col("item_id")))
    )
    # factores del producto
    cat_f = latent("c", "cat_id", 0.9)
    own_f = latent("n", "item_id", 0.45)
    items = items.select("*", *cat_f, *own_f)
    items = items.select(
        "item_id", "cat_id", "category", "rank_in_cat", "price", "item_bias", "product_name",
        *[(F.col(f"c{j}") + F.col(f"n{j}")).alias(f"q{j}") for j in range(K)],
    ).cache()

    # usuarios
    countries = ["MX", "CO", "AR", "CL", "PE", "ES", "US", "EC", "GT", "UY"]
    country_map = F.create_map(*[x for i, c in enumerate(countries) for x in (F.lit(i), F.lit(c))])
    users = (
        spark.range(n_users).withColumnRenamed("id", "user_id")
        # categorias favoritas
        .withColumn("fav1", F.floor(F.pow((F.abs(F.hash("user_id", F.lit("f1"))) % 10000) / 10000.0, 1.8) * N_CAT).cast("int"))
        .withColumn("fav2", (F.abs(F.hash("user_id", F.lit("f2"))) % N_CAT).cast("int"))
        .withColumn("user_bias", F.randn(SEED + 2) * 0.3)
        .withColumn("country", country_map[(F.abs(F.hash("user_id", F.lit("c"))) % 10).cast("int")])
        .withColumn("age", (18 + F.abs(F.hash("user_id", F.lit("a"))) % 55).cast("int"))
        .withColumn("signup_date", F.date_add(F.lit("2023-01-01"), (F.rand(SEED + 3) * 700).cast("int")))
    )
    users = users.select("*", *latent("p", "user_id", 0.9)).cache()

    # ratings
    # pocos usuarios y productos concentran muchos ratings
    items_per_cat = n_items // N_CAT
    ev = (
        spark.range(n_ratings).withColumnRenamed("id", "event_id")
        .withColumn("user_id", F.floor(F.pow(F.rand(SEED + 10), 2.5) * n_users).cast("long"))
        .withColumn("r_cat", F.rand(SEED + 11))
        .withColumn("r_rank", F.rand(SEED + 12))
        .withColumn("ts", F.lit(1672531200) + (F.rand(SEED + 13) * 700 * 86400).cast("long"))
    )
    ev = ev.join(F.broadcast(users.select("user_id", "fav1", "fav2")) if n_users <= 2_000_000
                 else users.select("user_id", "fav1", "fav2"), "user_id")
    ev = ev.withColumn(
        "cat_id",
        F.when(F.col("r_cat") < 0.55, F.col("fav1"))
         .when(F.col("r_cat") < 0.85, F.col("fav2"))
         .otherwise((F.col("r_cat") * 1000).cast("int") % N_CAT),
    ).withColumn(
        "item_id",
        (F.floor(F.pow(F.col("r_rank"), 2.2) * items_per_cat) * N_CAT + F.col("cat_id")).cast("long"),
    )

    dot = sum(F.col(f"p{j}") * F.col(f"q{j}") for j in range(K)) / K
    ratings = (
        ev.select("user_id", "item_id", "ts")
        .join(users.select("user_id", "user_bias", *[f"p{j}" for j in range(K)]), "user_id")
        .join(F.broadcast(items.select("item_id", "item_bias", *[f"q{j}" for j in range(K)])), "item_id")
        .withColumn("raw", F.lit(3.9) + F.col("user_bias") + F.col("item_bias")
                    + dot * 2.2 + F.randn(SEED + 20) * 0.6)
        .withColumn("rating", F.greatest(F.lit(1), F.least(F.lit(5), F.round("raw"))).cast("int"))
        .select("user_id", "item_id", "rating", "ts")
        # un rating por usuario y producto
        .dropDuplicates(["user_id", "item_id"])
    )

    # datos sucios para probar la limpieza
    dirty = ratings.sample(fraction=0.01, seed=SEED)
    dirty = dirty.withColumn("k", (F.rand(SEED + 30) * 4).cast("int")).select(
        F.when(F.col("k") == 0, None).otherwise(F.col("user_id")).alias("user_id"),
        F.when(F.col("k") == 3, F.col("item_id") + n_items * 10).otherwise(F.col("item_id")).alias("item_id"),
        F.when(F.col("k") == 1, F.lit(9)).otherwise(F.col("rating")).alias("rating"),
        "ts",
    )
    ratings_raw = ratings.unionByName(dirty).withColumn(
        "review_time", F.from_unixtime("ts", "yyyy-MM-dd HH:mm:ss")
    ).drop("ts")

    # guardar
    for sub in ("products", "users", "ratings"):
        shutil.rmtree(RAW / sub, ignore_errors=True)
    (ANALYTICS / "ingesta_amazon.json").unlink(missing_ok=True)

    (items.select("item_id", "product_name", "category", "price")
        .write.mode("overwrite").json(str(RAW / "products")))
    (users.select("user_id", F.lit(None).cast("string").alias("user_key"), "country", "age", "signup_date")
        .write.mode("overwrite").option("header", True).csv(str(RAW / "users")))
    (ratings_raw.repartition(32)
        .write.mode("overwrite").option("header", True).csv(str(RAW / "ratings")))

    n = spark.read.option("header", True).csv(str(RAW / "ratings")).count()
    print(f"OK. Ratings crudos escritos: {n:,} filas en {RAW / 'ratings'}")
    spark.stop()


if __name__ == "__main__":
    main()
