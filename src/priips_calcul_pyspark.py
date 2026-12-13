"""
Calcul PRIIPs (RTS 2017/653 modifié par 2021/2268) - produit de catégorie 2, version PySpark.
Équivalent de priips_calcul.py (pandas) et de priips_calcul.sql (Spark SQL).

- Indicateur de risque de marché (MRM) via VaR Cornish-Fisher
- Scénarios de performance : tensions, défavorable, intermédiaire, favorable

Usage :
    spark-submit priips_calcul_pyspark.py fichier_investing.csv [RHP_annees] [montant]
ou, depuis un notebook :
    from priips_calcul_pyspark import calculer
    risque, scenarios = calculer(spark, prix_df, rhp=5, montant=10000)
    (prix_df : DataFrame Spark avec colonnes `date` (DATE) et `prix` (DOUBLE))
"""
import math
import sys

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

JOURS_AN = 256                                   # convention RTS
SEUILS_MRM = [0.005, 0.05, 0.12, 0.20, 0.30, 0.80]


# ---------------------------------------------------------------- chargement
def charger_investing(spark: SparkSession, chemin: str) -> DataFrame:
    """Export Investing.com FR -> DataFrame(date, prix).
    header=False évite le BOM collé au nom de la 1re colonne ; la ligne d'en-tête est écartée
    car sa date ne peut pas être lue."""
    brut = spark.read.csv(chemin, header=False, encoding="UTF-8")
    return (brut
            .select(F.expr("try_to_date(regexp_replace(_c0, '[^0-9/]', ''), 'dd/MM/yyyy')").alias("date"),
                    F.expr("try_cast(replace(replace(_c1, '.', ''), ',', '.') as double)").alias("prix"))
            .where(F.col("date").isNotNull()))


# ---------------------------------------------------------------- formule
def var_cf(sig, z, n, mu1, mu2):
    """Rendement log au quantile z (Cornish-Fisher), annexe II/IV. Accepte floats ou Columns."""
    return (sig * math.sqrt(n) * (z
                                  + (z**2 - 1) / 6 * mu1 / math.sqrt(n)
                                  + (z**3 - 3 * z) / 24 * mu2 / n
                                  - (2 * z**3 - 5 * z) / 36 * mu1**2 / n)
            - 0.5 * sig**2 * n)


# ---------------------------------------------------------------- calcul
def calculer(spark: SparkSession, prix: DataFrame, rhp: int = 5, montant: float = 10000):
    """Retourne (risque, scenarios) : deux DataFrames Spark."""
    fin = prix.agg(F.max("date")).first()[0]

    # --- 1. Rendements log quotidiens sur 5 ans (le 1er cours ne sert que de base)
    w_date = Window.orderBy("date")
    p5 = prix.where(F.col("date") > F.add_months(F.lit(fin), -60))
    rend = (p5.withColumn("r", F.log(F.col("prix") / F.lag("prix").over(w_date)))
              .where(F.col("r").isNotNull())
              .select("date", "r")
              .cache())

    m = rend.agg(F.count("r").alias("nb"),
                 F.stddev_pop("r").alias("sigma"),
                 F.skewness("r").alias("mu1"),
                 F.kurtosis("r").alias("mu2")).first()          # excès de kurtosis, version population
    nb, sigma, mu1, mu2 = m["nb"], m["sigma"], m["mu1"], m["mu2"]

    # --- 2. Risque de marché
    var_ret = var_cf(sigma, -1.96, rhp * JOURS_AN, mu1, mu2)
    vev = (math.sqrt(3.842 - 2 * var_ret) - 1.96) / math.sqrt(rhp)
    mrm = 1 + sum(vev >= s for s in SEUILS_MRM)

    risque = spark.createDataFrame([(nb, sigma * math.sqrt(JOURS_AN), mu1, mu2, var_ret, vev, mrm)],
                                   "nb_rendements long, vol_annualisee double, asymetrie double, "
                                   "exces_kurtosis double, var_975_rendement_log double, vev double, mrm_sri int")

    # --- 3. Scénarios : fenêtres calendaires glissantes sur les 10 dernières années
    p10 = prix.where(F.col("date") > F.add_months(F.lit(fin), -120)).cache()
    max_p10 = p10.agg(F.max("date")).first()[0]
    b = p10.select(F.col("date").alias("d_b"), F.col("prix").alias("p_b"))

    lignes = []
    for ans in sorted({1, rhp}):
        debuts = (p10.select(F.col("date").alias("d0"), F.col("prix").alias("p0"))
                     .withColumn("d_fin", F.add_months("d0", 12 * ans))
                     .where(F.col("d_fin") <= F.lit(max_p10)))
        # fin de fenêtre = dernier cours connu à d_fin (robuste aux jours manquants)
        mult = (debuts.join(b, (b.d_b <= debuts.d_fin) & (b.d_b >= debuts.d0))
                      .groupBy("d0", "p0")
                      .agg((F.max_by("p_b", "d_b") / F.col("p0")).alias("multiple"))
                      .cache())
        defav, interm, fav = mult.agg(F.min("multiple"),
                                      F.expr("percentile(multiple, 0.5)"),
                                      F.max("multiple")).first()

        # Tensions : volatilité au quantile q de la volatilité glissante sur w jours
        w, q, z = (21, 0.99, -2.326) if ans <= 1 else (63, 0.90, -1.645)
        roll = (rend.withColumn("sig", F.stddev_pop("r").over(w_date.rowsBetween(-(w - 1), 0)))
                    .withColumn("rang", F.row_number().over(w_date))
                    .where(F.col("rang") >= w))
        sig_q = roll.agg(F.expr(f"percentile(sig, {q})")).first()[0]
        tension = math.exp(var_cf(sig_q, z, ans * JOURS_AN, mu1, mu2))

        for ordre, (nom, mult_s) in enumerate([("Tensions", tension), ("Défavorable", defav),
                                               ("Intermédiaire", interm), ("Favorable", fav)], start=1):
            lignes.append((ans, ordre, nom, float(round(montant * mult_s)),
                           round(mult_s ** (1.0 / ans) - 1, 4)))

    scenarios = (spark.createDataFrame(lignes, "horizon_ans int, ordre int, scenario string, "
                                               "montant_final double, rendement_annuel_moyen double")
                      .orderBy("horizon_ans", "ordre").drop("ordre")
                      .select("scenario", "horizon_ans", "montant_final", "rendement_annuel_moyen"))
    return risque, scenarios


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    chemin = sys.argv[1]
    rhp = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    montant = float(sys.argv[3]) if len(sys.argv) > 3 else 10000

    spark = SparkSession.builder.appName("priips").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    risque, scenarios = calculer(spark, charger_investing(spark, chemin), rhp, montant)
    risque.show(truncate=False)
    scenarios.show(truncate=False)
