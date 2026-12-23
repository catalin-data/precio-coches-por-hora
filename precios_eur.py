"""Precio en euros (anuncios europeos de octubre de 2026) por clase y tramo de matriculacion.

Uso: python precios_eur.py  -> datos/prep/precios_eur.json  {clase: [precio por tramo de ANOS]}

Las clases con pocos anuncios se estiman con una regresion sobre el precio britanico de DVM.
"""
import json
import pathlib
import re
import unicodedata

import numpy as np
import pandas as pd

from entrenar import ANOS

RAIZ = pathlib.Path(__file__).parent
PREP = RAIZ / "datos" / "prep"
MINIMO = 5
MARCAS = {"vauxhall": "opel", "mercedes": "mercedesbenz", "vw": "volkswagen", "dsautomobiles": "ds",
          "citroen": "citroen", "ssangyong": "ssangyong", "kgmobility": "ssangyong"}
# Nombres de DVM que en los anuncios europeos se llaman de otra forma
ALIAS = {"ceed": "ceed", "procceed": "proceed", "transportershuttle": "transporter", "partnertepee": "partner",
         "berlingomultispace": "berlingo", "grandc4picasso": "grandc4picasso", "loganmcv": "logan",
         "caddymaxi": "caddy", "caddymaxilife": "caddy", "landcruiser": "landcruiser",
         "2seriesactivetourer": "2er active tourer", "2seriesgrantourer": "2er gran tourer"}


def plano(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9+]", "", t)


def marca(t):
    return MARCAS.get(plano(t), plano(t))


def anuncios():
    d = pd.read_parquet(RAIZ / "datos" / "precios_eur" / "anuncios.parquet",
                        columns=["make", "model", "version", "price_eur", "first_registration_year"])
    d = d[d.price_eur.between(500, 1_500_000) & d.first_registration_year.between(ANOS[0], 2026)].copy()
    d["marca"], d["mod"] = d.make.map(marca), d.model.map(plano)
    d["texto"] = d["mod"] + "|" + d.version.fillna("").map(plano)
    return d


def filtro(d, m, modelo):
    """Anuncios de una clase, con las reglas de cada marca para BMW y Mercedes."""
    x, p = d[d.marca == marca(m)], plano(modelo)
    p = plano(ALIAS.get(p, p))
    if marca(m) == "bmw" and (s := re.fullmatch(r"(\d)series(.*)", p)):
        # En Europa se anuncian como 320, 318d... o "3er"
        return x[x["mod"].str.match(rf"(m?{s[1]}\d\d[a-z]*|{s[1]}er|{s[1]}series)") ]
    if marca(m) == "mercedesbenz" and (s := re.fullmatch(r"(amg)?([a-z]+)(class)?", p.replace("class", ""))):
        return x[x["mod"].str.match(rf"{s[2]}(\d|class|klasse|$)")]
    exacto = x[x["mod"] == p]
    return exacto if len(exacto) >= MINIMO else x[x["mod"].str.startswith(p)] if len(p) > 2 else exacto


def por_tramo(x):
    fin = ANOS[1:] + [9999]
    return [(float(v.median()), len(v)) if len(v := x.price_eur[x.first_registration_year.between(a, b - 1)]) else (np.nan, 0)
            for a, b in zip(ANOS, fin)]


def main():
    from identificar import tabla_libras
    clases = json.loads((PREP / "clases.json").read_text(encoding="utf-8"))
    gbp, d = tabla_libras(clases), anuncios()
    eur = np.full(gbp.shape, np.nan)
    n = np.zeros(gbp.shape, int)
    for i, (_, m, mod) in enumerate(clases):
        for j, (p, k) in enumerate(por_tramo(filtro(d, m, mod))):
            n[i, j] = k
            if k >= MINIMO:
                eur[i, j] = p
    directo = ~np.isnan(eur)
    # log(eur) = a_tramo + b * log(gbp), con las celdas que tienen ambos precios
    for j in range(len(ANOS)):
        ok = directo[:, j] & ~np.isnan(gbp[:, j])
        b, a = np.polyfit(np.log(gbp[ok, j]), np.log(eur[ok, j]), 1)
        r = np.corrcoef(np.log(gbp[ok, j]), np.log(eur[ok, j]))[0, 1]
        falta = ~directo[:, j] & ~np.isnan(gbp[:, j])
        eur[falta, j] = np.exp(a + b * np.log(gbp[falta, j]))
        print(f"tramo {ANOS[j]}+: {ok.sum()} con precio directo, {falta.sum()} estimados, correlacion GBP-EUR {r:.2f}")
    (PREP / "precios_eur.json").write_text(json.dumps(
        {g: [None if np.isnan(v) else round(float(v)) for v in eur[i]] for i, (g, _, _) in enumerate(clases)}))
    for q in ("Golf", "3 Series", "C Class", "Qashqai", "Cayenne", "Clio", "Corsa", "X5", "Sandero", "Model 3"):
        for i, c in enumerate(clases):
            if c[2] == q:
                print(f"{c[1]} {q}: " + "  ".join(f"{a}+: {e:.0f} ({k})" for a, e, k in zip(ANOS, eur[i], n[i])))


if __name__ == "__main__":
    main()
