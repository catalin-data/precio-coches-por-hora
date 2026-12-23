"""Descarga las imagenes nuevas de camaras publicas de la DGT (solo stdlib).

Uso: python recolector.py [--hasta "2026-12-22 22:05"] [--intervalo 60]
Usa If-Modified-Since: si la imagen no ha cambiado, no se vuelve a descargar.
"""
import argparse
import datetime as dt
import email.utils
import hashlib
import http.client
import json
import pathlib
import time
import urllib.error
import urllib.request

RAIZ = pathlib.Path(__file__).parent
URL = "https://etraffic.dgt.es/camarasEtraffic/{}.jpg"
CAMARAS = json.loads((RAIZ / "camaras.json").read_text(encoding="utf-8"))


def registrar(texto):
    linea = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {texto}"
    print(linea, flush=True)
    with open(RAIZ / "recolector.log", "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hasta", help="AAAA-MM-DD HH:MM, hora local")
    p.add_argument("--intervalo", type=int, default=60)
    a = p.parse_args()
    fin = dt.datetime.strptime(a.hasta, "%Y-%m-%d %H:%M") if a.hasta else None
    ultima, huella = {}, {}
    registrar(f"inicio: {len(CAMARAS)} camaras, hasta {fin}")
    while fin is None or dt.datetime.now() < fin:
        t0, nuevas, errores = time.time(), 0, 0
        for cam in CAMARAS:
            cab = {"User-Agent": "estudio-trafico/0.1"}
            if cam in ultima:
                cab["If-Modified-Since"] = ultima[cam]
            try:
                req = urllib.request.Request(URL.format(cam), headers=cab)
                with urllib.request.urlopen(req, timeout=15) as r:
                    datos, lm = r.read(), r.headers.get("Last-Modified")
            except urllib.error.HTTPError as e:
                errores += e.code != 304
                continue
            except (OSError, http.client.HTTPException, ValueError):  # corte de red o respuesta incompleta
                errores += 1
                continue
            if lm:
                ultima[cam] = lm
            h = hashlib.md5(datos).hexdigest()
            # Un archivo tan pequeno no es una foto valida
            if h == huella.get(cam) or len(datos) < 5000:
                continue
            huella[cam] = h
            cuando = email.utils.parsedate_to_datetime(lm).astimezone() if lm else dt.datetime.now()
            carpeta = RAIZ / "datos" / "frames" / f"{cuando:%Y-%m-%d}"
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / f"{cam}_{cuando:%H%M%S}.jpg").write_bytes(datos)
            nuevas += 1
        registrar(f"nuevas={nuevas} errores={errores}")
        time.sleep(max(5, a.intervalo - (time.time() - t0)))
    registrar("fin")


if __name__ == "__main__":
    main()
