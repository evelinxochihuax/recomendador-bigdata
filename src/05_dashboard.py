# Paso 5: genera dashboard/index.html con los resultados
import json

from pyspark.sql import functions as F

from common import ANALYTICS, CURATED, DASHBOARD, DATA, DB, RAW, ROOT, get_spark

N_SAMPLE_USERS = 300


def folder_mb(path):
    if not path.exists():
        return None
    if path.is_file():
        return round(path.stat().st_size / 2**20, 1)
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 1)


def storage_info(spark):
    # filas y tamaño de cada tabla
    rows = []
    desc = {
        "ratings": "Calificaciones limpias (cliente, producto, estrellas, fecha)",
        "products": "Catálogo: nombre, sección, precio, imagen, ASIN",
        "users": "Clientes y su ID original de Amazon",
        "recommendations": "Top-10 generado por el modelo para cada cliente",
    }
    for t, d in desc.items():
        parts = "year, month" if t == "ratings" else "-"
        rows.append({"tabla": f"{DB}.{t}", "contenido": d, "filas": spark.table(f"{DB}.{t}").count(),
                     "particiones": parts, "mb": folder_mb(CURATED / t)})
    return {"tablas": rows,
            "mb_origen": folder_mb(DATA / "amazon") if (DATA / "amazon").exists() else None,
            "mb_raw": folder_mb(RAW),
            "mb_curated": folder_mb(CURATED)}


def main():
    spark = get_spark("05-dashboard")
    eda = json.loads((ANALYTICS / "eda.json").read_text())
    metrics = json.loads((ANALYTICS / "metricas.json").read_text())
    quality = json.loads((ANALYTICS / "calidad_datos.json").read_text())

    ratings = spark.table(f"{DB}.ratings")
    products = spark.table(f"{DB}.products")
    recs = spark.table(f"{DB}.recommendations")
    users = spark.table(f"{DB}.users")

    # 300 usuarios de ejemplo para el buscador
    sample = (ratings.groupBy("user_id").count().filter("count >= 8")
              .orderBy(F.rand(7)).limit(N_SAMPLE_USERS))
    hist = (ratings.join(sample.select("user_id"), "user_id")
            .join(products, "item_id")
            .select("user_id", "item_id", "product_name", "category", "rating", "review_time", "parent_asin", "image_url"))
    hist_rows = hist.orderBy("user_id", F.desc("rating"), F.desc("review_time")).collect()
    rec_rows = (recs.join(sample.select("user_id"), "user_id")
                .join(products.select("item_id", "parent_asin", "image_url"), "item_id", "left")
                .orderBy("user_id", "pos").collect())
    user_rows = users.join(sample.select("user_id"), "user_id").collect()

    demo = {}
    for u in user_rows:
        demo[u.user_id] = {"country": u.country, "age": u.age, "user_key": u.user_key,
                          "history": [], "recs": []}
    for r in hist_rows:
        demo[r.user_id]["history"].append(
            [r.product_name, r.category, r.rating, str(r.review_time)[:10], r.parent_asin, r.image_url])
    for r in rec_rows:
        demo[r.user_id]["recs"].append(
            [r.pos, r.product_name, r.category, r.price, r.predicted_rating, r.parent_asin,
             r.image_url, r.score])
    # categorias favoritas de cada usuario
    for u in demo.values():
        cats = {}
        for h in u["history"]:
            cats[h[1]] = cats.get(h[1], 0) + 1
        u["top_cats"] = sorted(cats, key=cats.get, reverse=True)[:3]

    ing_file = ANALYTICS / "ingesta_amazon.json"
    ingesta = json.loads(ing_file.read_text()) if ing_file.exists() else None
    payload = {"eda": eda, "metrics": metrics, "quality": quality, "ingesta": ingesta,
               "storage": storage_info(spark),
               "demo": {str(k): v for k, v in sorted(demo.items())}}
    template = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, default=str))
    out = DASHBOARD / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"Dashboard generado: {out}  ({out.stat().st_size / 1024:.0f} KB)")
    spark.stop()


if __name__ == "__main__":
    main()
