"""Comprueba si la diferencia entre franjas es fiable: margenes de error y perfil por media hora.

Uso: python comprobaciones.py [--dia AAAA-MM-DD] [--modelos modelos/a.pt modelos/b.pt] [--grafico docs/perfil.svg]

1. Intervalo del 95 % remuestreando imagenes (los coches de una misma foto no son independientes).
   Con --modelos repite el calculo con varias versiones: si cambia mucho, el resultado no es solido.
2. Precio y confianza por media hora: un salto al anochecer apunta a la imagen y no al trafico.
"""
import argparse
import pathlib
import sqlite3

import numpy as np
import pandas as pd

from analizar import BD, dif_camaras, franja

RAIZ = pathlib.Path(__file__).parent
REPETICIONES = 300


def reclasificar(d, ruta):
    """Vuelve a valorar los coches ya detectados con otra version del modelo."""
    import torch
    from PIL import Image, ImageFile

    from identificar import Clasificador, recorte
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    xs = []
    for r, g in d.groupby("ruta", sort=False):
        im = Image.open(RAIZ / "datos" / "frames" / r).convert("RGB")
        xs += [recorte(im, c) for c in g[["x1", "y1", "x2", "y2"]].to_numpy()]
    clas = Clasificador(ruta)
    sal = [clas(q) for q in torch.stack(xs).split(128)]
    return d.assign(precio=torch.cat([s[2] for s in sal]).cpu().numpy(),
                    confianza=torch.cat([s[0].max(1).values for s in sal]).cpu().numpy())


def intervalo(a, b, rnd):
    ga, gb = [[g for _, g in z.groupby("ruta")] for z in (a, b)]
    difs = [dif_camaras(pd.concat([ga[i] for i in rnd.integers(0, len(ga), len(ga))]),
                        pd.concat([gb[i] for i in rnd.integers(0, len(gb), len(gb))])) for _ in range(REPETICIONES)]
    return np.expm1(np.nanpercentile(difs, [2.5, 97.5]))


def margenes(d, nombre, franjas, b):
    d = d.dropna(subset=["precio"])
    d = d.assign(logp=np.log(d.precio))
    fb, rnd = franja(d, b), np.random.default_rng(0)
    for t in franjas:
        fa = franja(d, t)
        if fa.empty or fb.empty:
            print(f"{nombre}  {t}: sin datos")
            continue
        lo, hi = intervalo(fa, fb, rnd)
        print(f"{nombre}  {t} vs {b}: {fa.precio.mean():.0f} / {fb.precio.mean():.0f}  "
              f"dif {np.expm1(dif_camaras(fa, fb)):+.1%} [{lo:+.1%}, {hi:+.1%}]  "
              f"confianza {fa.confianza.median():.2f} / {fb.confianza.median():.2f}  n {len(fa)} / {len(fb)}", flush=True)


def perfil(d, minimo=20):
    """Media por media hora y diferencia a igualdad de camara (regresion camara + tramo)."""
    d = d.dropna(subset=["precio"])
    d = d.assign(t=d.momento.dt.floor("30min").dt.strftime("%H:%M"))
    d = d[d.groupby("t").precio.transform("size") >= minimo]
    ref = "17:00" if (d.t == "17:00").any() else d.t.min()
    x = pd.get_dummies(d[["camara", "t"]], dtype=float).drop(columns=[f"t_{ref}"])
    b = dict(zip(x.columns, np.linalg.lstsq(x.to_numpy(), np.log(d.precio.to_numpy()), rcond=None)[0]))
    g = d.groupby("t").agg(coches=("precio", "size"), media=("precio", "mean"), confianza=("confianza", "median"),
                           dudosos=("confianza", lambda s: (s < 0.1).mean()))
    g[f"vs_{ref}"] = [np.expm1(b.get(f"t_{t}", 0)) for t in g.index]
    return g


def grafico(g, ruta):
    """Dibuja el perfil en SVG, sin dependencias."""
    x = np.linspace(60, 700, len(g))
    p, c = g.media.to_numpy(), g.confianza.to_numpy()
    base, techo = np.floor(p.min() / 1000 - 1) * 1000, p.max()
    yp, yc = 230 - (p - base) / (techo - base) * 140, 400 - c / max(c.max(), 0.01) * 100
    eur = lambda v: f"{v:,.0f} €".replace(",", ".")

    def serie(y, texto, marcas):
        s = '<polyline fill="none" stroke="#8a8a84" stroke-width="1.5" points="{}"/>'.format(
            " ".join(f"{a:.0f},{b:.0f}" for a, b in zip(x, y)))
        for i, (a, b) in enumerate(zip(x, y)):
            s += f'<circle cx="{a:.0f}" cy="{b:.0f}" r="4.5" fill="{"#2a78d6" if c[i] < 0.1 else "#8a8a84"}"/>'
            if i in marcas:
                s += f'<text x="{a:.0f}" y="{b + (22 if b == y.max() else -12):.0f}" text-anchor="middle" font-weight="600">{texto(i)}</text>'
        return s

    horas = "".join(f'<text x="{a:.0f}" y="428" text-anchor="middle" fill="#666">{t}</text>'
                    for a, t in zip(x, g.index) if t.endswith("00"))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" font-family="sans-serif" font-size="12" fill="#1a1a1a">'
        '<rect width="760" height="450" fill="#fff"/>'
        '<text x="24" y="28" font-size="16" font-weight="600">El precio estimado sube cuando el modelo deja de reconocer los coches</text>'
        f'<text x="24" y="56" fill="#666">Precio medio estimado por media hora (eje desde {eur(base)}). Azul: confianza menor de 0,1</text>'
        + serie(yp, lambda i: eur(p[i]), {int(p.argmin()), len(p) - 1})
        + '<text x="24" y="276" fill="#666">Confianza mediana del modelo (de 0 a 1)</text>'
        + serie(yc, lambda i: f"{c[i]:.2f}".replace(".", ","), {int(c.argmax()), len(c) - 1})
        + f'<line x1="44" x2="716" y1="408" y2="408" stroke="#bbb"/>{horas}</svg>', encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dia", help="AAAA-MM-DD; por defecto, el ultimo con datos")
    p.add_argument("--b", default="21:00-22:00")
    p.add_argument("--franjas", nargs="+", default=["17:00-19:00", "17:00-18:00", "18:30-19:00", "19:00-21:00"])
    p.add_argument("--modelos", nargs="*", default=[], type=pathlib.Path)
    p.add_argument("--grafico", type=pathlib.Path)
    a = p.parse_args()
    d = pd.read_sql("SELECT * FROM coches ORDER BY ruta, id", sqlite3.connect(BD), parse_dates=["momento"])
    if d.empty:
        raise SystemExit("No hay coches: ejecuta antes identificar.py")
    dia = d.momento.dt.strftime("%Y-%m-%d")
    d = d[dia == (a.dia or dia.max())]
    print(f"Dia {a.dia or dia.max()}. El margen no incluye la variacion entre dias ni los errores del modelo.\n")
    if a.modelos:
        for m in a.modelos:
            margenes(reclasificar(d, m), m.stem, a.franjas, a.b)
    else:
        margenes(d, "base de datos", a.franjas, a.b)
    g = perfil(d)
    print("\n" + g.round(3).to_string())
    if a.grafico:
        grafico(g, a.grafico)


if __name__ == "__main__":
    main()
