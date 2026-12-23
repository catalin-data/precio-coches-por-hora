"""Compara el precio de los coches entre dos franjas horarias.

Uso: python analizar.py [--a 17:00-19:00] [--b 21:00-22:00] [--conf 0.0] [--dias laborables|finde|todos]

La unidad de analisis es el dia (no el coche): los coches de un mismo dia no son independientes.
Dentro de cada dia se compara camara a camara, para que no cuente la mezcla de camaras.
"""
import argparse
import pathlib
import sqlite3

import numpy as np
import pandas as pd
from scipy import stats

BD = pathlib.Path(__file__).parent / "datos" / "coches.db"


def franja(d, texto):
    ini, fin = texto.split("-")
    h = d.momento.dt.strftime("%H:%M")
    return d[(h >= ini) & (h < fin)]


def dif_camaras(a, b):
    """Diferencia media de log-precio b-a, ponderando cada camara por su muestra efectiva."""
    ga, gb = a.groupby("camara").logp.agg(["mean", "size"]), b.groupby("camara").logp.agg(["mean", "size"])
    j = ga.merge(gb, left_index=True, right_index=True, suffixes=("_a", "_b"))
    if j.empty:
        return np.nan
    w = j.size_a * j.size_b / (j.size_a + j.size_b)
    return float(((j.mean_b - j.mean_a) * w).sum() / w.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="17:00-19:00")
    p.add_argument("--b", default="21:00-22:00")
    p.add_argument("--conf", type=float, default=0.0, help="confianza minima del modelo identificado")
    p.add_argument("--dias", default="laborables", choices=["laborables", "finde", "todos"])
    a = p.parse_args()
    bd = sqlite3.connect(BD)
    d = pd.read_sql("SELECT * FROM coches", bd, parse_dates=["momento"])
    im = pd.read_sql("SELECT * FROM imagenes", bd, parse_dates=["momento"])
    sin = d.precio.isna().mean()
    d = d.dropna(subset=["precio"])
    print(f"coches sin precio conocido, excluidos: {sin:.1%}")
    if a.dias != "todos":
        d = d[(d.momento.dt.day_of_week < 5) == (a.dias == "laborables")]
        im = im[(im.momento.dt.day_of_week < 5) == (a.dias == "laborables")]
    d = d.assign(logp=np.log(d.precio), dia=d.momento.dt.date)
    print(f"{'franja':14}{'imagenes':>9}{'coches':>8}{'media':>9}{'mediana':>9}{'confianza':>11}{'utiles/detect.':>16}{'luz':>6}")
    trozos = []
    for t in (a.a, a.b):
        f, i = franja(d, t), franja(im, t)
        f = f[f.confianza >= a.conf]
        trozos.append(f)
        if len(f):
            print(f"{t:14}{len(i):9}{len(f):8}{f.precio.mean():9.0f}{f.precio.median():9.0f}{f.confianza.median():11.2f}"
                  f"{i.utiles.sum() / max(1, i.detectados.sum()):16.0%}{f.luz.mean():6.2f}")
        else:
            print(f"{t:14}{len(i):9}       0  sin datos")
    fa, fb = trozos
    if fa.empty or fb.empty:
        return
    ca, cb = fa.confianza.median(), fb.confianza.median()
    if min(ca, cb) < 0.1 or max(ca, cb) > 1.5 * min(ca, cb):
        print("\nAVISO: NO CONCLUYENTE. El modelo no reconoce igual de bien los coches de ambas franjas "
              f"(confianza {ca:.2f} y {cb:.2f}): la diferencia puede deberse a la imagen y no al trafico.")
    difs = pd.Series({dia: dif_camaras(fa[fa.dia == dia], fb[fb.dia == dia])
                      for dia in sorted(set(fa.dia) & set(fb.dia))}).dropna()
    print("\nDiferencia B-A por dia, a igualdad de camara:")
    for dia, v in difs.items():
        print(f"  {dia}: {np.expm1(v):+.1%}")
    if len(difs) >= 5:
        t = stats.ttest_1samp(difs, 0)
        ci = t.confidence_interval()
        print(f"Media: {np.expm1(difs.mean()):+.1%}  IC 95 %: {np.expm1(ci.low):+.1%} a {np.expm1(ci.high):+.1%}  "
              f"p={t.pvalue:.3f}  ({len(difs)} dias)")
    else:
        print(f"Solo {len(difs)} dia(s) con ambas franjas: hacen falta al menos 5 para un intervalo, y 20-30 para concluir.")


if __name__ == "__main__":
    main()
