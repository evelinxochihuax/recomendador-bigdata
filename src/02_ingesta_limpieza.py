# Paso 2: limpieza y guardado
# lee los datos de raw, aplica 4 reglas de calidad y guarda en parquet + tablas hive
import json

from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

from common import ANALYTICS, CURATED, DB, RAW, ensure_dirs, get_spark

RATINGS_SCHEMA = T.StructType([
    T.StructField("user_id", T.LongType()),
    T.StructField("item_id", T.LongType()),
    T.StructField("rating", T.IntegerType()),
    T.StructField("review_time", T.TimestampType()),
])
PRODUCTS_SCHEMA = T.StructType([
    T.StructField("item_id", T.LongType()),
    T.StructField("product_name", T.StringType()),
    T.StructField("category", T.StringType()),
    T.StructField("price", T.DoubleType()),
    T.StructField("parent_asin", T.StringType()),
    T.StructField("image_url", T.StringType()),
])
USERS_SCHEMA = T.StructType([
    T.StructField("user_id", T.LongType()),
    T.StructField("user_key", T.StringType()),
    T.StructField("country", T.StringType()),
    T.StructField("age", T.IntegerType()),
    T.StructField("signup_date", T.DateType()),
])


def main():
    ensure_dirs()
    spark = get_spark("02-ingesta-limpieza")

    ratings = spark.read.option("header", True).schema(RATINGS_SCHEMA).csv(str(RAW / "ratings"))
    products = spark.read.schema(PRODUCTS_SCHEMA).json(str(RAW / "products"))
    users = spark.read.option("header", True).schema(USERS_SCHEMA).csv(str(RAW / "users"))

    quality = {"ratings_crudos": ratings.count()}

    # regla 1: sin nulos
    r1 = ratings.dropna(subset=["user_id", "item_id", "rating", "review_time"])
    quality["descartados_nulos"] = quality["ratings_crudos"] - r1.count()

    # regla 2: rating entre 1 y 5
    r2 = r1.filter(F.col("rating").between(1, 5))
    n2 = r2.count()
    quality["descartados_rating_fuera_rango"] = quality["ratings_crudos"] - quality["descartados_nulos"] - n2

    # regla 3: el usuario y el producto tienen que existir
    r3 = (r2.join(products.select("item_id"), "item_id", "left_semi")
            .join(users.select("user_id"), "user_id", "left_semi"))
    n3 = r3.count()
    quality["descartados_id_inexistente"] = n2 - n3

    # regla 4: un rating por usuario y producto
    r4 = (r3.withColumn("rn", F.row_number().over(
              Window.partitionBy("user_id", "item_id").orderBy(F.col("review_time").desc())))
            .filter("rn = 1").drop("rn"))
    r4 = (r4.withColumn("year", F.year("review_time"))
            .withColumn("month", F.month("review_time")))
    r4.cache()
    quality["ratings_limpios"] = r4.count()
    quality["descartados_duplicados"] = n3 - quality["ratings_limpios"]

    # guardar en parquet y registrar en hive
    spark.sql(f"CREATE DATABASE IF NOT EXISTS {DB}")
    (r4.repartition("year", "month").write.mode("overwrite")
        .partitionBy("year", "month").format("parquet")
        .option("path", str(CURATED / "ratings"))
        .saveAsTable(f"{DB}.ratings"))
    (products.dropDuplicates(["item_id"]).write.mode("overwrite").format("parquet")
        .option("path", str(CURATED / "products")).saveAsTable(f"{DB}.products"))
    (users.dropDuplicates(["user_id"]).write.mode("overwrite").format("parquet")
        .option("path", str(CURATED / "users")).saveAsTable(f"{DB}.users"))

    quality["productos"] = spark.table(f"{DB}.products").count()
    quality["usuarios"] = spark.table(f"{DB}.users").count()

    (ANALYTICS / "calidad_datos.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False))
    print(json.dumps(quality, indent=2, ensure_ascii=False))
    spark.sql(f"SHOW TABLES IN {DB}").show()
    spark.stop()


if __name__ == "__main__":
    main()
