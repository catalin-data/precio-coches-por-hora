"""Detecta los coches de las imagenes recogidas, estima modelo, ano y precio, y lo guarda en SQLite.

Uso: python identificar.py            procesa solo las imagenes nuevas
     python identificar.py --rehacer  vuelve a clasificar todo (p. ej. tras reentrenar)
"""
import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sqlite3

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

from entrenar import ANOS, TAM, crear, normalizar

RAIZ = pathlib.Path(__file__).parent
PREP = RAIZ / "datos" / "prep"
BD = RAIZ / "datos" / "coches.db"
ANCHO_MIN, ALTO_MIN = 40, 28  # px; por debajo no hay informacion para distinguir modelos
# Zonas con coches aparcados: (x1, y1, x2, y2) en pixeles; no es trafico
APARCAMIENTOS = {"995": [(180, 190, 365, 345)]}

ESQUEMA = """
CREATE TABLE IF NOT EXISTS imagenes(ruta TEXT PRIMARY KEY, camara TEXT, momento TEXT, detectados INT, utiles INT, luz REAL);
CREATE TABLE IF NOT EXISTS coches(
  id INTEGER PRIMARY KEY, ruta TEXT, camara TEXT, momento TEXT,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL, conf_deteccion REAL, luz REAL,
  marca TEXT, modelo TEXT, ano INT, confianza REAL, top5 TEXT, precio REAL);
"""


class Clasificador:
    def __init__(self, ruta=RAIZ / "modelos" / "mejor.pt", disp=None):
        self.disp = disp or ("cuda" if torch.cuda.is_available() else "cpu")
        e = torch.load(ruta, map_location=self.disp, weights_only=True)
        self.clases = e.get("clases") or json.loads((PREP / "clases.json").read_text(encoding="utf-8"))
        self.m = crear(e["red"], len(self.clases), pesos=False).to(self.disp).eval()
        self.m.load_state_dict(e["modelo"])
        cal = RAIZ / "modelos" / "calibracion.json"
        self.temp = json.loads(cal.read_text())["temperatura"] if cal.exists() else 1.0
        # Si un modelo figura dos veces en la lista, su probabilidad se suma en la primera
        nombres = [(m, n) for _, m, n in self.clases]
        self.unica = torch.tensor([nombres.index(x) for x in nombres], device=self.disp)
        self.precios = torch.tensor(tabla_precios(self.clases), device=self.disp, dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, x):
        """x: float [0,1] (n,3,TAM,TAM) -> prob. de modelo, prob. de tramo de ano, precio esperado"""
        x = x.to(self.disp)
        s = self.m(normalizar(x)) + self.m(normalizar(x.flip(3)))
        n = len(self.clases)
        pc, pa = (s[:, :n] / 2 / self.temp).softmax(1), (s[:, n:] / 2).softmax(1)
        pc = torch.zeros_like(pc).index_add_(1, self.unica, pc)
        # Solo cuentan combinaciones modelo-ano que existieron
        conj = pc[:, :, None] * pa[:, None, :] * ~self.precios.isnan()
        conj = conj / conj.sum((1, 2), keepdim=True).clamp_min(1e-9)
        precio = (conj * self.precios.nan_to_num()).sum((1, 2))
        # Si lo mas probable es un modelo sin precio conocido, no se inventa uno
        sin = pc[:, self.precios.isnan().all(1)].sum(1) > 0.5
        return pc, pa, torch.where(sin, torch.nan, precio)


def tabla_precios(clases):
    """Precio en euros de 2026 por clase y tramo de anos (lo genera precios_eur.py)."""
    t = json.loads((PREP / "precios_eur.json").read_text())
    return np.array([[np.nan if v is None else v for v in t[g]] for g, _, _ in clases], float)


def tabla_libras(clases):
    """Mediana de los anuncios por modelo y tramo de anos (libras, anuncios de ~2018)."""
    crudo = json.loads((PREP / "precios.json").read_text())
    t = np.full((len(clases), len(ANOS)), np.nan)
    for i, (g, _, _) in enumerate(clases):
        for j, a in enumerate(ANOS):
            fin = ANOS[j + 1] if j + 1 < len(ANOS) else 9999
            v = [(p, n) for y, (p, n) in crudo[g].items() if a <= int(y) < fin]
            if v:
                t[i, j] = sum(p * n for p, n in v) / sum(n for _, n in v)
    return t


def recorte(im, caja, margen=1.08):
    """Cuadrado centrado en el coche, como los encuadres de entrenamiento."""
    x1, y1, x2, y2 = caja
    cx, cy, l = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * margen / 2
    a = np.asarray(im)
    yy = np.clip(np.linspace(cy - l, cy + l, 192), 0, a.shape[0] - 1)
    xx = np.clip(np.linspace(cx - l, cx + l, 192), 0, a.shape[1] - 1)
    # Bilineal con el borde replicado
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    y1_, x1_ = np.minimum(y0 + 1, a.shape[0] - 1), np.minimum(x0 + 1, a.shape[1] - 1)
    fy, fx = (yy - y0)[:, None, None], (xx - x0)[None, :, None]
    r = (a[y0][:, x0] * (1 - fx) + a[y0][:, x1_] * fx) * (1 - fy) + (a[y1_][:, x0] * (1 - fx) + a[y1_][:, x1_] * fx) * fy
    t = torch.from_numpy(r.astype(np.float32) / 255).permute(2, 0, 1)[None]
    return F.interpolate(t, (TAM, TAM), mode="area" if l * 2 > TAM else "bilinear")[0]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rehacer", action="store_true")
    a = p.parse_args()
    bd = sqlite3.connect(BD)
    bd.executescript(ESQUEMA)
    if a.rehacer:
        bd.executescript("DELETE FROM coches; DELETE FROM imagenes;")
    hechas = {r[0] for r in bd.execute("SELECT ruta FROM imagenes")}
    todas = sorted((RAIZ / "datos" / "frames").rglob("*.jpg"), key=lambda r: (r.stem.split("_")[0], r.parent.name, r.stem))
    clas, det, previas, nuevas, total = Clasificador(), YOLO(RAIZ / "modelos" / "yolo11s.pt"), {}, 0, 0
    huellas = set()
    for ruta in todas:
        cam, hora = ruta.stem.split("_")
        clave = f"{ruta.parent.name}/{ruta.name}"
        huella = hashlib.md5(ruta.read_bytes()).digest()
        if huella in huellas:  # la DGT a veces vuelve a publicar la misma imagen
            continue
        huellas.add(huella)
        if clave in hechas:
            previas[cam] = [r for r in bd.execute("SELECT x1,y1,x2,y2 FROM coches WHERE ruta=?", (clave,))]
            continue
        momento = dt.datetime.strptime(f"{ruta.parent.name} {hora}", "%Y-%m-%d %H%M%S").isoformat(" ")
        try:
            im = Image.open(ruta).convert("RGB")
        except OSError:
            continue
        luz = float(np.asarray(im.convert("L")).mean() / 255)
        W, H = im.size
        res = det.predict(im, imgsz=1280, classes=[2], conf=0.4, iou=0.5, verbose=False)[0].boxes
        cajas = [(b, c) for b, c in zip(res.xyxy.tolist(), res.conf.tolist())]
        utiles = [(b, c) for b, c in cajas
                  if b[2] - b[0] >= ANCHO_MIN and b[3] - b[1] >= ALTO_MIN
                  and b[0] > 3 and b[1] > 3 and b[2] < W - 3 and b[3] < H - 3
                  # misma posicion exacta que en la imagen anterior: aparcado o parado
                  and all(iou(b, q) < 0.85 for q in previas.get(cam, []))]
        # Un coche tapado por otro mas cercano mezcla dos modelos en el recorte
        utiles = [(b, c) for b, c in utiles if not any(o is not b and o[3] > b[3] and iou(b, o) > 0.15 for o, _ in cajas)]
        previas[cam] = [b for b, _ in cajas]
        utiles = [(b, c) for b, c in utiles if not any(
            z[0] < (b[0] + b[2]) / 2 < z[2] and z[1] < (b[1] + b[3]) / 2 < z[3] for z in APARCAMIENTOS.get(cam, []))]
        bd.execute("INSERT INTO imagenes VALUES(?,?,?,?,?,?)", (clave, cam, momento, len(cajas), len(utiles), luz))
        if utiles:
            x = torch.stack([recorte(im, b) for b, _ in utiles])
            pc, pa, precio = clas(x)
            top = pc.topk(5, 1)
            for i, (b, c) in enumerate(utiles):
                g = [clas.clases[j] for j in top.indices[i].tolist()]
                t5 = [[f"{m} {n}", round(q, 3)] for (_, m, n), q in zip(g, top.values[i].tolist())]
                bd.execute("INSERT INTO coches VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (clave, cam, momento, *b, c, float(x[i].mean()), g[0][1], g[0][2],
                            ANOS[int(pa[i].argmax())], top.values[i, 0].item(), json.dumps(t5), precio[i].item()))
        nuevas, total = nuevas + 1, total + len(utiles)
        if nuevas % 100 == 0:
            bd.commit()
            print(f"{nuevas} imagenes, {total} coches", flush=True)
    bd.commit()
    print(f"Procesadas {nuevas} imagenes nuevas, {total} coches utiles")


if __name__ == "__main__":
    main()
