# Paso 3: analisis exploratorio con Spark SQL
# guarda los resultados en data/analytics/eda.json para el dashboard
import json

from common import ANALYTICS, DB, get_spark


def rows(df):
    return [r.asDict() for r in df.collect()]


def main():
    spark = get_spark("03-eda")
    q = spark.sql
    q(f"USE {DB}")

    eda = {}
    g = q("""
        SELECT COUNT(*) AS n_ratings, COUNT(DISTINCT user_id) AS n_users_activos,
               COUNT(DISTINCT item_id) AS n_items_activos, ROUND(AVG(rating), 3) AS rating_medio,
               MIN(review_time) AS desde, MAX(review_time) AS hasta
        FROM ratings""").first().asDict()
    g["desde"], g["hasta"] = str(g["desde"]), str(g["hasta"])
    g["densidad_pct"] = round(100 * g["n_ratings"] / (g["n_users_activos"] * g["n_items_activos"]), 5)
    g["dispersion_pct"] = round(100 - g["densidad_pct"], 5)
    eda["resumen"] = g

    eda["distribucion_rating"] = rows(q(
        "SELECT rating, COUNT(*) AS n FROM ratings GROUP BY rating ORDER BY rating"))

    eda["ratings_por_mes"] = rows(q("""
        SELECT format_string('%d-%02d', year, month) AS mes, COUNT(*) AS n, ROUND(AVG(rating),3) AS rating_medio
        FROM ratings GROUP BY year, month ORDER BY year, month"""))

    eda["categorias"] = rows(q("""
        SELECT p.category, COUNT(*) AS n_ratings, ROUND(AVG(r.rating),3) AS rating_medio,
               COUNT(DISTINCT r.user_id) AS n_users, ROUND(AVG(p.price),2) AS precio_medio
        FROM ratings r JOIN products p ON r.item_id = p.item_id
        GROUP BY p.category ORDER BY n_ratings DESC"""))

    eda["top_productos"] = rows(q("""
        SELECT p.item_id, p.product_name, p.category, p.parent_asin, p.image_url, COUNT(*) AS n_ratings, ROUND(AVG(r.rating),2) AS rating_medio
        FROM ratings r JOIN products p ON r.item_id = p.item_id
        GROUP BY p.item_id, p.product_name, p.category, p.parent_asin, p.image_url
        ORDER BY n_ratings DESC LIMIT 12"""))

    eda["paises"] = rows(q("""
        SELECT u.country, COUNT(*) AS n_ratings, COUNT(DISTINCT u.user_id) AS n_users
        FROM ratings r JOIN users u ON r.user_id = u.user_id
        GROUP BY u.country ORDER BY n_ratings DESC"""))

    # cuantos ratings tiene cada usuario y que tan concentrados estan los productos
    eda["actividad_usuarios"] = rows(q("""
        WITH c AS (SELECT user_id, COUNT(*) AS n FROM ratings GROUP BY user_id)
        SELECT CASE WHEN n = 1 THEN '1' WHEN n <= 5 THEN '2-5' WHEN n <= 10 THEN '6-10'
                    WHEN n <= 25 THEN '11-25' WHEN n <= 50 THEN '26-50' WHEN n <= 100 THEN '51-100'
                    ELSE '>100' END AS bucket,
               MIN(n) AS orden, COUNT(*) AS n_users
        FROM c GROUP BY 1 ORDER BY orden"""))

    pop = q("""
        WITH c AS (SELECT item_id, COUNT(*) AS n FROM ratings GROUP BY item_id),
             r AS (SELECT n, PERCENT_RANK() OVER (ORDER BY n DESC) AS pr FROM c)
        SELECT ROUND(SUM(CASE WHEN pr <= 0.01 THEN n END) / SUM(n) * 100, 2) AS top1pct,
               ROUND(SUM(CASE WHEN pr <= 0.10 THEN n END) / SUM(n) * 100, 2) AS top10pct,
               ROUND(SUM(CASE WHEN pr <= 0.20 THEN n END) / SUM(n) * 100, 2) AS top20pct
        FROM r""").first().asDict()
    eda["concentracion_popularidad"] = pop

    out = ANALYTICS / "eda.json"
    out.write_text(json.dumps(eda, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(eda["resumen"], indent=2, ensure_ascii=False))
    print("Concentración:", pop)
    print(f"EDA guardado en {out}")
    spark.stop()


if __name__ == "__main__":
    main()
