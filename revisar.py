"""Comprobacion a ojo con coches de las camaras, a ciegas.

python revisar.py muestra N SALIDA [--ancho-min 60] [--desde HH:MM --hasta HH:MM]
    guarda hojas SALIDA_1.png... numeradas, SIN prediccion
python revisar.py puntuar 0 SALIDA
    compara datos/etiquetas_SALIDA.csv (n,marca,modelo) con el modelo
"""
import argparse
import csv
import hashlib
import pathlib
import random

from PIL import Image, ImageDraw, ImageFile, ImageFont

ImageFile.LOAD_TRUNCATED_IMAGES = True
RAIZ = pathlib.Path(__file__).parent
CELDA, COLS, FILAS = 300, 5, 4


def muestra(a):
    """Detecta en CPU y guarda datos/muestra_NOMBRE.csv y hojas numeradas, sin prediccion alguna."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    det, cand, vistos = YOLO(RAIZ / "modelos" / "yolo11s.pt"), [], set()
    rutas = sorted((RAIZ / "datos" / "frames").rglob("*.jpg"))
    random.Random(9).shuffle(rutas)  # imagenes al azar hasta reunir coches de sobra
    for f in rutas:
        if len(cand) >= 1.3 * a.n:
            break
        hora = f.stem.split("_")[1]
        if not a.desde.replace(":", "") <= hora[:4] < a.hasta.replace(":", ""):
            continue
        h = hashlib.md5(f.read_bytes()).digest()  # la DGT a veces repite la misma imagen
        if h in vistos:
            continue
        vistos.add(h)
        im = Image.open(f).convert("RGB")
        for x1, y1, x2, y2 in det.predict(im, imgsz=1280, classes=[2], conf=0.4, device="cpu", verbose=False)[0].boxes.xyxy.tolist():
            if x2 - x1 >= a.ancho_min and min(x1, y1) > 3 and x2 < im.width - 3 and y2 < im.height - 3:
                cand.append((f"{f.parent.name}/{f.name}", *(round(v, 1) for v in (x1, y1, x2, y2))))
    random.Random(5).shuffle(cand)
    cand = cand[:a.n]
    with open(RAIZ / "datos" / f"muestra_{pathlib.Path(a.salida).name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "ruta", "x1", "y1", "x2", "y2"])
        w.writerows((k + 1, *c) for k, c in enumerate(cand))
    letra, por_hoja = ImageFont.load_default(22), COLS * FILAS
    for h in range(0, len(cand), por_hoja):
        hoja = Image.new("RGB", (CELDA * COLS, CELDA * FILAS))
        dib = ImageDraw.Draw(hoja)
        for k, (ruta, x1, y1, x2, y2) in enumerate(cand[h:h + por_hoja]):
            im = Image.open(RAIZ / "datos" / "frames" / ruta).convert("RGB")
            l, cx, cy = max(x2 - x1, y2 - y1) * 0.56, (x1 + x2) / 2, (y1 + y2) / 2
            r = im.crop((int(cx - l), int(cy - l), int(cx + l), int(cy + l))).resize((CELDA, CELDA), Image.LANCZOS)
            pos = (k % COLS * CELDA, k // COLS * CELDA)
            hoja.paste(r, pos)
            dib.rectangle((*pos, pos[0] + 110, pos[1] + 28), fill="black")
            dib.text((pos[0] + 4, pos[1]), f"{h + k + 1}: {x2 - x1:.0f}px", fill="yellow", font=letra)
        hoja.save(f"{a.salida}_{h // por_hoja + 1}.png")
    print(f"{len(cand)} coches en {-(-len(cand) // por_hoja)} hojas")


def puntuar(a):
    """Etiquetas: datos/etiquetas_NOMBRE.csv con n,marca,modelo,cubierto.

    cubierto=0: modelo o generacion que no existe en los datos de entrenamiento.
    """
    import torch
    from identificar import Clasificador, recorte
    nombre = pathlib.Path(a.salida).name
    clas = Clasificador(disp=a.disp)
    with open(RAIZ / "datos" / f"muestra_{nombre}.csv", encoding="utf-8") as f:
        cajas = {r["n"]: r for r in csv.DictReader(f)}
    cuenta = {"0": [0] * 4, "1": [0] * 4}
    with open(RAIZ / "datos" / f"etiquetas_{nombre}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["marca"]:
                continue
            c = cajas[r["n"]]
            b = [float(c[k]) for k in ("x1", "y1", "x2", "y2")]
            pc, _, precio = clas(torch.stack([recorte(Image.open(RAIZ / "datos" / "frames" / c["ruta"]).convert("RGB"), b)]))
            v, t = pc[0].topk(5)
            nom = [clas.clases[i][1:] for i in t.tolist()]
            ok_m = nom[0][0].lower() == r["marca"].lower()
            bien = [[x.lower() for x in q] == [r["marca"].lower(), r["modelo"].lower()] for q in nom]
            ok = "MODELO" if bien[0] else "top5" if any(bien) else ""
            for k, v_ in enumerate((1, ok_m, bien[0], any(bien))):
                cuenta[r["cubierto"]][k] += v_
            print(f"{r['n']:>3} {b[2] - b[0]:4.0f}px  {r['marca'] + ' ' + r['modelo']:<26} -> {' '.join(nom[0]):<30}"
                  f"{v[0]:.2f} {precio[0]:7.0f}  {'marca ' if ok_m else ''}{ok}")
    for k, t in (("1", "Modelos presentes en el entrenamiento"), ("0", "Modelos o generaciones ausentes")):
        n, a_, b_, c_ = cuenta[k]
        print(f"{t}: {n} coches, marca {a_}, modelo {b_}, entre los 5 primeros {c_}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("orden", choices=["muestra", "puntuar"])
    p.add_argument("n", type=int, nargs="?", default=40)
    p.add_argument("salida", nargs="?", default="hoja")
    p.add_argument("--ancho-min", type=float, default=60)
    p.add_argument("--desde", default="00:00")
    p.add_argument("--hasta", default="24:00")
    p.add_argument("--disp", default=None, help="cuda o cpu")
    a = p.parse_args()
    muestra(a) if a.orden == "muestra" else puntuar(a)
