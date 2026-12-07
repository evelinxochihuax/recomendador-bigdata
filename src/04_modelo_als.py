# Paso 4: modelo de recomendacion con ALS (Spark MLlib)
# - ALS explicito: predice las estrellas, se mide con RMSE
# - ALS implicito: ordena productos, se mide con precision/recall/NDCG@10
# se comparan contra la media global y contra "los mas populares"
import argparse
import json
import time

from pyspark.ml.evaluation import RankingEvaluator, RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import ANALYTICS, CURATED, DB, MODELS, get_spark

K = 10                 # top 10
RELEVANT = 4           # relevante = 4 o 5 estrellas
MAX_EVAL_USERS = 20000 # usuarios para evaluar
SEED = 42


def top_k_excluding_seen(cands, seen, score_col):
    # quita lo que ya califico y deja el top 10
    w = Window.partitionBy("user_id").orderBy(F.col(score_col).desc())
    return (cands.join(seen, ["user_id", "item_id"], "left_anti")
                 .withColumn("pos", F.row_number().over(w))
                 .filter(F.col("pos") <= K))


def ranking_metrics(recs, truth):
    pred = (recs.groupBy("user_id")
                .agg(F.sort_array(F.collect_list(F.struct("pos", "item_id"))).alias("s"))
                .select("user_id", F.col("s.item_id").cast("array<double>").alias("prediction")))
    lab = truth.groupBy("user_id").agg(F.collect_set(F.col("item_id").cast("double")).alias("label"))
    df = lab.join(pred, "user_id", "left").withColumn(
        "prediction", F.coalesce("prediction", F.array().cast("array<double>"))).cache()
    out = {}
    for m, name in [("precisionAtK", "precision@k"), ("recallAtK", "recall@k"),
                    ("ndcgAtK", "ndcg@k"), ("meanAveragePrecisionAtK", "map@k")]:
        ev = RankingEvaluator(metricName=m, k=K, labelCol="label", predictionCol="prediction")
        out[name] = round(ev.evaluate(df), 5)
    df.unpersist()
    return out


def als_base(**kw):
    return ALS(userCol="user_id", itemCol="item_id", ratingCol="rating", maxIter=12,
               checkpointInterval=5, seed=SEED, **kw)


def topk_from_model(model, users, seen):
    cands = (model.recommendForUserSubset(users, K + 50)
             .select("user_id", F.explode("recommendations").alias("r"))
             .select("user_id", F.col("r.item_id").alias("item_id"), F.col("r.rating").alias("score")))
    return top_k_excluding_seen(cands, seen, "score")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="omite la búsqueda de hiperparámetros")
    args = ap.parse_args()

    spark = get_spark("04-modelo-als")
    t0 = time.time()
    ratings = spark.table(f"{DB}.ratings").select(
        "user_id", "item_id", F.col("rating").cast("float").alias("rating"))
    n_items_total = spark.table(f"{DB}.products").count()

    train, test = ratings.randomSplit([0.8, 0.2], seed=SEED)
    train = train.cache()
    test = test.cache()
    print(f"train={train.count():,}  test={test.count():,}")
    seen = train.select("user_id", "item_id")
    rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")

    # 1) ALS explicito
    tuning_exp, tuning_imp = [], []
    exp_params = {"rank": 20, "regParam": 0.1}
    imp_params = {"rank": 10, "regParam": 0.1, "alpha": 1.0}
    if not args.fast:
        als = als_base(coldStartStrategy="drop")
        grid = (ParamGridBuilder().addGrid(als.rank, [10, 20])
                .addGrid(als.regParam, [0.1, 0.3, 1.0]).build())
        tvs = TrainValidationSplit(estimator=als, estimatorParamMaps=grid, evaluator=rmse_eval,
                                   trainRatio=0.9, seed=SEED, parallelism=2).fit(train)
        for pm, metric in zip(grid, tvs.validationMetrics):
            tuning_exp.append({"rank": pm[als.rank], "regParam": pm[als.regParam], "rmse_val": round(metric, 4)})
        b = min(tuning_exp, key=lambda d: d["rmse_val"])
        exp_params = {"rank": b["rank"], "regParam": b["regParam"]}
        print("Búsqueda explícito:", tuning_exp)
    exp_model = als_base(coldStartStrategy="drop", **exp_params).fit(train)

    pred = exp_model.transform(test).cache()
    rmse = rmse_eval.evaluate(pred)
    mae = RegressionEvaluator(metricName="mae", labelCol="rating", predictionCol="prediction").evaluate(pred)
    pred.unpersist()
    mu = train.agg(F.avg("rating")).first()[0]
    rmse_base = rmse_eval.evaluate(test.withColumn("prediction", F.lit(mu).cast("float")))
    print(f"ALS explícito {exp_params}: RMSE={rmse:.4f} MAE={mae:.4f} (media global RMSE={rmse_base:.4f})")

    # 2) ALS implicito
    if not args.fast:
        tr2, val = train.randomSplit([0.9, 0.1], seed=SEED + 1)
        tr2 = tr2.cache()
        val_truth = val.filter(F.col("rating") >= RELEVANT).select("user_id", "item_id")
        val_users = val_truth.select("user_id").distinct().orderBy(F.rand(SEED)).limit(MAX_EVAL_USERS).cache()
        val_truth = val_truth.join(val_users, "user_id", "left_semi")
        for rank in (10, 20):
            for alpha in (1.0, 5.0):
                mdl = als_base(implicitPrefs=True, rank=rank, regParam=0.1, alpha=alpha).fit(tr2)
                mt = ranking_metrics(topk_from_model(mdl, val_users, tr2.select("user_id", "item_id")), val_truth)
                tuning_imp.append({"rank": rank, "regParam": 0.1, "alpha": alpha, "ndcg_val": mt["ndcg@k"]})
                print("  implícito", tuning_imp[-1], flush=True)
        b = max(tuning_imp, key=lambda d: d["ndcg_val"])
        imp_params = {"rank": b["rank"], "regParam": b["regParam"], "alpha": b["alpha"]}
        tr2.unpersist()
    imp_model = als_base(implicitPrefs=True, **imp_params).fit(train)
    t_train = time.time() - t0

    # 3) metricas en test
    truth_all = test.filter(F.col("rating") >= RELEVANT).select("user_id", "item_id")
    eval_users = truth_all.select("user_id").distinct().orderBy(F.rand(SEED)).limit(MAX_EVAL_USERS).cache()
    truth = truth_all.join(eval_users, "user_id", "left_semi")

    imp_recs = topk_from_model(imp_model, eval_users, seen).cache()
    m_imp = ranking_metrics(imp_recs, truth)
    cov_imp = imp_recs.select("item_id").distinct().count() / n_items_total

    exp_recs = topk_from_model(exp_model, eval_users, seen).cache()
    m_exp = ranking_metrics(exp_recs, truth)
    cov_exp = exp_recs.select("item_id").distinct().count() / n_items_total

    # baseline: recomendar los mas populares
    popular = (train.filter(F.col("rating") >= RELEVANT).groupBy("item_id").count()
               .orderBy(F.desc("count")).limit(K + 100))
    pop_cands = eval_users.crossJoin(F.broadcast(popular)).withColumnRenamed("count", "score")
    pop_recs = top_k_excluding_seen(pop_cands, seen, "score").cache()
    m_pop = ranking_metrics(pop_recs, truth)
    cov_pop = pop_recs.select("item_id").distinct().count() / n_items_total

    metrics = {
        "k": K,
        "umbral_relevancia": RELEVANT,
        "usuarios_evaluados_ranking": eval_users.count(),
        "n_train": train.count(),
        "n_test": test.count(),
        "hiperparametros_explicito": exp_params,
        "hiperparametros_implicito": imp_params,
        "busqueda_explicito": tuning_exp,
        "busqueda_implicito": tuning_imp,
        "segundos_entrenamiento": round(t_train, 1),
        "als_explicito": {"rmse": round(rmse, 4), "mae": round(mae, 4), **m_exp,
                          "cobertura_catalogo": round(cov_exp, 4)},
        "als_implicito": {**m_imp, "cobertura_catalogo": round(cov_imp, 4)},
        "baseline_media_global": {"rmse": round(rmse_base, 4)},
        "baseline_popularidad": {**m_pop, "cobertura_catalogo": round(cov_pop, 4)},
    }
    (ANALYTICS / "metricas.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # 4) guardar modelos y recomendaciones
    exp_model.write().overwrite().save(str(MODELS / "als_explicito"))
    imp_model.write().overwrite().save(str(MODELS / "als_implicito"))

    # top 10 para todos los usuarios
    all_users = ratings.select("user_id").distinct()
    final = topk_from_model(imp_model, all_users, ratings.select("user_id", "item_id"))
    final = exp_model.setColdStartStrategy("nan").transform(final.select("user_id", "item_id", "pos", "score"))
    final = final.join(spark.table(f"{DB}.products"), "item_id").select(
        "user_id", "pos", "item_id", "product_name", "category", "price",
        F.round("score", 4).alias("score"),
        F.round(F.least(F.lit(5.0), F.greatest(F.lit(1.0), "prediction")), 2).alias("predicted_rating"))
    (final.write.mode("overwrite").format("parquet")
        .option("path", str(CURATED / "recommendations"))
        .saveAsTable(f"{DB}.recommendations"))
    print(f"Recomendaciones guardadas en {DB}.recommendations. Tiempo total {time.time() - t0:.0f}s")
    spark.stop()


if __name__ == "__main__":
    main()
