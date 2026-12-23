"""Descarga por tramos en paralelo, reanudable y con verificacion MD5.

Uso: python descargar.py URL DESTINO TAMANO MD5 [hilos]
"""
import concurrent.futures as cf
import hashlib
import json
import pathlib
import sys
import threading
import time
import urllib.request

TRAMO = 32 * 1024 * 1024


def main():
    url, destino, tam, md5 = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    hilos = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    estado = destino.with_name(destino.name + ".json")
    hechos = set(json.loads(estado.read_text())) if estado.exists() and parcial.exists() else set()
    if not parcial.exists():
        with open(parcial, "wb") as f:
            f.truncate(tam)
    cerrojo, t0, bajado = threading.Lock(), time.time(), 0

    def tramo(i):
        nonlocal bajado
        ini, fin = i * TRAMO, min(tam, (i + 1) * TRAMO) - 1
        for intento in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={ini}-{fin}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise OSError(f"el servidor no admite tramos ({r.status})")
                    datos = r.read()
                if len(datos) != fin - ini + 1:
                    raise OSError("tramo incompleto")
                break
            except OSError as e:
                print(f"tramo {i} intento {intento + 1}: {e}", flush=True)
                time.sleep(min(30, 2 ** intento))
        else:
            raise RuntimeError(f"tramo {i} fallido")
        with cerrojo:
            with open(parcial, "r+b") as f:
                f.seek(ini)
                f.write(datos)
            hechos.add(i)
            estado.write_text(json.dumps(sorted(hechos)))
            bajado += len(datos)
            v = bajado / (time.time() - t0) / 1e6
            falta = (tam - len(hechos) * TRAMO) / 1e6 / v / 60
            if len(hechos) % 10 == 0:
                print(f"{len(hechos) * TRAMO / tam:.0%} {v:.1f} MB/s, faltan {max(0, falta):.0f} min", flush=True)

    pendientes = [i for i in range((tam + TRAMO - 1) // TRAMO) if i not in hechos]
    with cf.ThreadPoolExecutor(hilos) as ex:
        list(ex.map(tramo, pendientes))
    h = hashlib.md5()
    with open(parcial, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    if h.hexdigest() != md5:
        sys.exit(f"MD5 incorrecto: {h.hexdigest()}")
    parcial.rename(destino)
    estado.unlink(missing_ok=True)
    print(f"OK {destino} en {time.time() - t0:.0f} s, MD5 verificado", flush=True)


if __name__ == "__main__":
    main()
