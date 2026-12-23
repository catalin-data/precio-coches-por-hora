"""Recorta los coches de las fotos de Commons y los guarda en el mismo formato que preparar.py.

Uso: python preparar_extra.py [cpu|cuda]
Genera parte_x.bin/.csv y clases_todas.json (clases de DVM + clases recientes que no estuvieran ya) y amplia precios_eur.json.
La separacion train/val/test se hace por autor dentro de cada modelo: nunca hay fotos de una misma
sesion en ambos lados.
"""
import csv
import hashlib
import io
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

import commons
from entrenar import ANOS, LADO
from precios_eur import MINIMO, anuncios, filtro

RAIZ = pathlib.Path(__file__).parent
PREP = RAIZ / "datos" / "prep"


def particion(clave):
    h = int(hashlib.md5(clave.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 17 else "train"


def main():
    disp = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if disp == "cpu":
        torch.set_num_threads(3)
    base = json.loads((PREP / "clases.json").read_text(encoding="utf-8"))
    extra = commons.clases()
    # Un modelo que ya existe en DVM aporta sus fotos a esa clase, sin crear otra igual
    conocidas = {(m, n) for _, m, n in base}
    todas = base + [[f"x{i:03}", c["marca"], c["modelo"]] for i, c in enumerate(extra)
                    if (c["marca"], c["modelo"]) not in conocidas]
    indice = {(m, n): k for k, (_, m, n) in enumerate(todas)}
    desde = {(c["marca"], c["modelo"]): int(c["desde"]) for c in extra}

    d, eur = anuncios(), json.loads((PREP / "precios_eur.json").read_text())
    eur = {g: v for g, v in eur.items() if not g.startswith("x")}
    sin = []
    for i, c in enumerate(extra):
        x = filtro(d, c["marca"], c["anuncio"])
        x = x[x.first_registration_year >= int(c["desde"])]
        p = round(float(x.price_eur.median())) if len(x) >= MINIMO else None
        if p is None:
            sin.append(f"{c['marca']} {c['modelo']} ({len(x)})")
        # Son coches de 2017 en adelante: un solo precio, en el ultimo tramo de anos
        eur[f"x{i:03}"] = [None] * (len(ANOS) - 1) + [p]
    print(f"clases recientes: {len(extra)}, sin precio suficiente: {sin}")

    det = YOLO(RAIZ / "modelos" / "yolo11s-seg.pt")
    filas = list(csv.DictReader(open(commons.RAIZ / "lista.csv", encoding="utf-8")))
    n, cuenta = 0, {}
    with open(PREP / "parte_x.bin", "wb") as sal, open(PREP / "parte_x.csv", "w", newline="", encoding="utf-8") as fc:
        w = csv.writer(fc)
        w.writerow(["pos", "tam", "clase", "ano", "vista", "particion"])
        for i, r in enumerate(filas):
            f = commons.RAIZ / "img" / f"{i:05}.jpg"
            k = indice.get((r["marca"], r["modelo"]))
            if k is None or not f.exists():
                continue
            try:
                im = Image.open(f).convert("RGB")
            except OSError:
                continue
            res = det.predict(im, imgsz=320, conf=0.5, classes=[2, 5, 7], device=disp, verbose=False, retina_masks=True)[0]
            if res.masks is None:
                continue
            m = res.masks.data
            j = int(m.flatten(1).sum(1).argmax())
            m = m[j].cpu().numpy() > 0.5
            x1, y1, x2, y2 = res.boxes.xyxy[j].tolist()
            # Fuera: coches pequenos, cortados por el borde o poco visibles (tapados)
            if x2 - x1 < 90 or m.mean() < 0.08 or x1 < 2 and x2 > im.width - 2 or m.sum() < 0.5 * (x2 - x1) * (y2 - y1):
                continue
            l, cx, cy = max(x2 - x1, y2 - y1) * 0.52, (x1 + x2) / 2, (y1 + y2) / 2
            q = tuple(round(v) for v in (cx - l, cy - l, cx + l, cy + l))
            rec = im.crop(q).resize((LADO, LADO), Image.BILINEAR)
            fondo = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).crop(q).resize((LADO, LADO), Image.BILINEAR)) < 128
            b = io.BytesIO()
            rec.save(b, "JPEG", quality=92)
            pos = sal.tell()
            sal.write(b.getvalue() + np.packbits(fondo).tobytes())
            w.writerow([pos, len(b.getvalue()), k, max(2018, desde[r["marca"], r["modelo"]]), "",
                        particion(r["modelo"] + r["autor"])])
            n, cuenta[k] = n + 1, cuenta.get(k, 0) + 1
    (PREP / "clases_todas.json").write_text(json.dumps(todas, ensure_ascii=False), encoding="utf-8")
    (PREP / "precios_eur.json").write_text(json.dumps(eur))
    print(f"{n} coches de {len(filas)} fotos")
    print("con menos de 20:", [f"{todas[k][1]} {todas[k][2]}: {cuenta.get(k, 0)}" for k in map(indice.get, desde) if cuenta.get(k, 0) < 20])


if __name__ == "__main__":
    main()
