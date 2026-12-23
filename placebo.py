"""Control: cuanto 'sube' el precio si a los MISMOS coches de la tarde se les pone imagen de noche.

Uso: python placebo.py [--desde 13:30 --hasta 17:30]

Toma coches reales captados con luz, les anade oscuridad y estela de movimiento, y vuelve a estimar
su precio. Los coches no cambian, asi que cualquier diferencia la crea la camara y no el trafico.
"""
import argparse
import pathlib
import sqlite3

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile

from entrenar import mover
from identificar import BD, Clasificador, recorte

ImageFile.LOAD_TRUNCATED_IMAGES = True
RAIZ = pathlib.Path(__file__).parent
BORDE = 32


def movida(x, largo, g):
    """Estela de longitud 'largo' (fraccion del recorte) en direccion al azar, sin bordes negros."""
    if not largo:
        return x
    n, d, lado = len(x), x.device, x.shape[-1]
    q = F.pad(x, (BORDE,) * 4, mode="replicate")
    ang = torch.empty(n, 1, 1, 1, device=d).uniform_(-1.2, 1.2, generator=g)
    k = largo * lado / q.shape[-1]
    return mover(q, k * ang.cos(), k * ang.sin())[:, :, BORDE:-BORDE, BORDE:-BORDE]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--desde", default="13:30")
    p.add_argument("--hasta", default="17:30")
    a = p.parse_args()
    d = pd.read_sql("SELECT * FROM coches ORDER BY ruta", sqlite3.connect(BD), parse_dates=["momento"])
    h = d.momento.dt.strftime("%H:%M")
    d = d[(h >= a.desde) & (h < a.hasta)]
    xs = []
    for ruta, g in d.groupby("ruta"):
        im = Image.open(RAIZ / "datos" / "frames" / ruta).convert("RGB")
        xs += [recorte(im, c) for c in g[["x1", "y1", "x2", "y2"]].to_numpy()]
    clas = Clasificador()
    x = torch.stack(xs).to(clas.disp)
    print(f"{len(x)} coches reales de {a.desde} a {a.hasta}\n")
    print(f"{'imagen':34}{'media':>8}{'vs original':>13}{'log-dif.':>10}{'confianza':>11}{'mismo modelo':>14}{'senal':>7}")
    base = None
    for nombre, largo, luz in (("original", 0, 1), ("oscura", 0, 0.5), ("estela 12 %", 0.12, 1), ("estela 25 %", 0.25, 1),
                               ("oscura + estela 12 %", 0.12, 0.5), ("oscura + estela 25 %", 0.25, 0.5)):
        g = torch.Generator(clas.disp).manual_seed(5)
        P, C, K = [], [], []
        for q in (movida(x, largo, g) * luz).split(128):
            pc, _, precio = clas(q)
            P.append(precio), C.append(pc.max(1).values), K.append(pc.argmax(1))
        P, C, K = (torch.cat(v).cpu().numpy() for v in (P, C, K))
        base = base or (P, K)
        ok = ~np.isnan(P) & ~np.isnan(base[0])
        lp, lb = np.log(P[ok]), np.log(base[0][ok])
        print(f"{nombre:34}{P[ok].mean():8.0f}{P[ok].mean() / base[0][ok].mean() - 1:+13.1%}{np.expm1((lp - lb).mean()):+10.1%}"
              f"{np.median(C):11.2f}{(K == base[1]).mean():14.0%}{np.polyfit(lb, lp, 1)[0]:7.2f}")


if __name__ == "__main__":
    main()
