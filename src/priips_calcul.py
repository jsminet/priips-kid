"""
Calcul PRIIPs (RTS 2017/653 modifié par 2021/2268) - produit de catégorie 2
- Indicateur de risque de marché (MRM) via VaR Cornish-Fisher (annexe II)
- Scénarios de performance : tensions, défavorable, intermédiaire, favorable (annexe IV)

Usage : python priips_calcul.py fichier_investing.csv [RHP_annees] [montant]
ex: python priips_calcul.py fichier.csv 5 10000
Le fichier doit être un export "Données historiques" d'Investing.com (FR).
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

FICHIER = sys.argv[1]
RHP = int(sys.argv[2]) if len(sys.argv) > 2 else 5          # période de détention recommandée (ans)
MONTANT = float(sys.argv[3]) if len(sys.argv) > 3 else 10000
JOURS_AN = 256                                               # convention RTS

# ---------- 1. Chargement ----------
df = pd.read_csv(FICHIER, encoding="utf-8-sig")
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
df["Prix"] = (df["Dernier"].astype(str).str.replace(".", "", regex=False)
              .str.replace(",", ".").astype(float))
df = df.sort_values("Date").set_index("Date")["Prix"] 

# ---------- 2. Risque de marché (5 dernières années) ----------
fin = df.index[-1]
p5 = df[df.index > fin - pd.DateOffset(years=5)]
r = np.log(p5).diff().dropna()                                # rendements logarithmiques quotidiens
N = RHP * JOURS_AN
sigma = r.std(ddof=0)
mu1 = skew(r)                                                 # asymétrie
mu2 = kurtosis(r)                                             # excès de kurtosis


def var_cf(sig, z, n):
    """Rendement au quantile z, développement de Cornish-Fisher (annexe II/IV)."""
    return (sig * np.sqrt(n) * (
                                z + (z**2 - 1) / 6 * mu1 / np.sqrt(n)
                                + (z**3 - 3 * z) / 24 * mu2 / n
                                - (2 * z**3 - 5 * z) / 36 
                                * mu1**2 / n
                                )
            - 0.5 * sig**2 * n)


var_ret = var_cf(sigma, -1.96, N)                              # VaR 97,5 %
vev = (np.sqrt(3.842 - 2 * var_ret) - 1.96) / np.sqrt(RHP)     # volatilité équivalente VaR
seuils = [0.005, 0.05, 0.12, 0.20, 0.30, 0.80]
mrm = 1 + sum(vev >= s for s in seuils)

# ---------- 3. Scénarios de performance (10 dernières années) ----------
p10 = df[df.index > fin - pd.DateOffset(years=10)]


def fenetres(prix, ans):
    """Rendements sur toutes les fenêtres glissantes de 'ans' années."""
    n = ans * JOURS_AN
    v = prix.values
    return v[n:] / v[:-n] if len(v) > n else np.array([])


def scenario_tension(ans):
    n = ans * JOURS_AN
    w, q, z = (21, 0.99, -2.326) if ans <= 1 else (63, 0.90, -1.645)
    vol_glissante = r.rolling(w).std(ddof=0).dropna()
    sig_s = np.quantile(vol_glissante, q)
    return np.exp(var_cf(sig_s, z, n))


resultats = {}
for ans in sorted({1, RHP}):
    m = fenetres(p10, ans)
    resultats[ans] = {
        "Tensions": scenario_tension(ans),
        "Défavorable": m.min(),
        "Intermédiaire": np.median(m),
        "Favorable": m.max(),
    }

# ---------- 4. Affichage ----------
print(f"Données : {df.index[0]:%d/%m/%Y} -> {fin:%d/%m/%Y} ({len(df)} cours)")
print(f"\n--- Risque de marché (5 ans, {len(r)} rendements) ---")
print(f"Volatilité annualisée : {sigma*np.sqrt(JOURS_AN):.2%}")
print(f"Asymétrie : {mu1:.3f} | Excès de kurtosis : {mu2:.3f}")
print(f"VaR 97,5 % (rendement log sur {RHP} ans) : {var_ret:.4f}")
print(f"VEV : {vev:.2%}  ->  MRM / SRI = {mrm} sur 7")

print(f"\n--- Scénarios pour {MONTANT:,.0f} € investis ---")
lignes = []
for sc in ["Tensions", "Défavorable", "Intermédiaire", "Favorable"]:
    ligne = {"Scénario": sc}
    for ans in resultats:
        x = resultats[ans][sc]
        ligne[f"{ans} an(s) - montant"] = round(MONTANT * x)
        ligne[f"{ans} an(s) - rdt annuel moyen"] = f"{x**(1/ans)-1:.1%}"
    lignes.append(ligne)
tab = pd.DataFrame(lignes).set_index("Scénario")
print(tab.to_string())
tab.to_csv("scenarios_resultats.csv", encoding="utf-8-sig", sep=",")
