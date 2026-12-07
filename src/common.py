# Rutas del proyecto y la SparkSession que usan todos los pasos
import os
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# carpetas del data lake
RAW = DATA / "raw"                 # datos sin limpiar
CURATED = DATA / "curated"         # datos limpios en parquet
ANALYTICS = DATA / "analytics"     # jsons con resultados
MODELS = ROOT / "models"
WAREHOUSE = DATA / "warehouse"     # tablas de hive
DASHBOARD = ROOT / "dashboard"

DB = "retail"  # base de datos en hive


def get_spark(app_name: str, hive: bool = True) -> SparkSession:
    # spark local con hive, para un cluster se cambia SPARK_MASTER
    master = os.environ.get("SPARK_MASTER", "local[*]")
    driver_mem = os.environ.get("SPARK_DRIVER_MEMORY", "6g")
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.warehouse.dir", str(WAREHOUSE))
        .config("spark.sql.session.timeZone", "UTC")
        # el metastore se guarda en data/
        .config("spark.hadoop.javax.jdo.option.ConnectionURL",
                f"jdbc:derby:;databaseName={DATA / 'metastore_db'};create=true")
        .config("spark.driver.extraJavaOptions", f"-Dderby.system.home={DATA}")
    )
    if hive:
        builder = builder.enableHiveSupport()
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir(str(DATA / "checkpoints"))
    return spark


def ensure_dirs():
    for p in (RAW, CURATED, ANALYTICS, MODELS, WAREHOUSE, DASHBOARD):
        p.mkdir(parents=True, exist_ok=True)
