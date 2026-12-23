"""Mide el clasificador en anuncios que no se usaron para entrenar.

1. Ajusta la temperatura (confianzas realistas) con validacion -> modelos/calibracion.json
2. Con test: acierto y calidad del precio segun los px de ancho del coche, de dia y de noche.
   'sesgo' = precio medio estimado / precio medio real - 1. Si cambia entre dia y noche,
   esa diferencia es un artefacto de la camara y no del trafico.
"""
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from entrenar import Fotos, degradar, normalizar
from identificar import Clasificador

RAIZ = pathlib.Path(__file__).parent
N_TEST = 2500


def salidas(clas, ds, res, luz=None, estela=None):
    g = torch.Generator(clas.disp).manual_seed(1)
    L, C, T, P, Q = [], [], [], [], []
    for x, c, t, _ in DataLoader(ds, 128):
        x = degradar(x.to(clas.disp).float() / 255, g, res, luz, estela)
        with torch.no_grad():
            L.append(clas.m(normalizar(x)))
            pc, _, precio = clas(x)
            P.append(precio), Q.append(pc)
        C.append(c), T.append(t)
    return torch.cat(L), torch.cat(C).to(clas.disp), torch.cat(T).to(clas.disp), torch.cat(P), torch.cat(Q)


def main():
    clas = Clasificador()
    clas.temp = 1.0
    n = len(clas.clases)
    rnd = np.random.default_rng(0)
    val, test = Fotos("val"), Fotos("test")
    val = Subset(val, rnd.permutation(len(val))[:3000].tolist())
    test = Subset(test, rnd.permutation(len(test))[:N_TEST].tolist())
    s, c, *_ = salidas(clas, val, None)
    temps = np.linspace(0.4, 2.0, 33)
    nll = [F.cross_entropy(s[:, :n] / float(t), c).item() for t in temps]
    clas.temp = float(temps[int(np.argmin(nll))])
    (RAIZ / "modelos" / "calibracion.json").write_text(json.dumps({"temperatura": clas.temp}))
    print(f"temperatura = {clas.temp:.2f}\n")
    print(f"{'px':>4} {'luz':>8} {'top1':>7} {'top5':>7} {'marca':>7} {'ano':>6} {'corr.precio':>12} {'sesgo':>8} {'senal':>6}")
    marcas = torch.tensor([sorted({x[1] for x in clas.clases}).index(x[1]) for x in clas.clases], device=clas.disp)
    filas = []
    for res in (45, 60, 80):
        for nombre, luz, est in (("dia", 0, 0), ("noche", 1, 0), ("movida", 1, 0.12), ("m.movida", 1, 0.25)):
            s, c, t, p, q = salidas(clas, test, res, luz, est)
            c = clas.unica[c]
            top = q.topk(5, 1).indices
            real = clas.precios[c, t]
            ok = ~real.isnan() & ~p.isnan()
            corr = np.corrcoef(p[ok].log().cpu(), real[ok].log().cpu())[0, 1]
            f = dict(px=res, luz=nombre, top1=(top[:, 0] == c).float().mean().item(),
                     top5=(top == c[:, None]).any(1).float().mean().item(),
                     marca=(marcas[top[:, 0]] == marcas[c]).float().mean().item(),
                     ano=(s[:, n:].argmax(1) == t).float().mean().item(), corr=float(corr),
                     sesgo=(p[ok].mean() / real[ok].mean() - 1).item(),
                     # cuanto queda de una diferencia real de precio (1 = toda, 0 = nada)
                     senal=float(np.polyfit(real[ok].log().cpu(), p[ok].log().cpu(), 1)[0]))
            filas.append(f)
            print(f"{res:4} {nombre:>8} {f['top1']:7.1%} {f['top5']:7.1%} {f['marca']:7.1%} {f['ano']:6.1%} "
                  f"{f['corr']:12.2f} {f['sesgo']:+8.1%} {f['senal']:6.2f}", flush=True)
    (RAIZ / "modelos" / "validacion.json").write_text(json.dumps(filas, indent=1))


if __name__ == "__main__":
    main()
