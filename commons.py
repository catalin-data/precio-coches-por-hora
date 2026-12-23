"""Fotos con licencia libre (Wikimedia Commons) de coches posteriores a DVM-CAR (2019-2026).

Uso: python commons.py lista   -> datos/commons/lista.csv (con autor y licencia de cada foto)
     python commons.py fotos   -> datos/commons/img/*.jpg (330 px, reanudable, ritmo moderado)
"""
import csv
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

RAIZ = pathlib.Path(__file__).parent / "datos" / "commons"
API = "https://commons.wikimedia.org/w/api.php"
MAX = 130
MAX_FOTOS = 80
EXCLUIR = re.compile(r"interi|innen|engine|motorraum|cockpit|dashboard|armatur|\b(badge|emblem|logo|wheel|felge|seats|sitz|"
                     r"boot|key|map|cup|trunk|tcr|sales|graph|concept|rally\w*|racing)\b|diecast|scale.model|crash|"
                     r"charging.port|kofferraum|steering|infotain|competition|police|fire engine|"
                     r"\.(svg|png|gif|tiff?|webm|pdf|ogv)$", re.I)
# marca | modelo | nombre del modelo en los anuncios | primer ano | categorias de Commons
CLASES = """
Tesla|Model 3|Model 3|2019|Tesla Model 3
Tesla|Model Y|Model Y|2020|Tesla Model Y
Cupra|Formentor|Formentor|2020|Cupra Formentor
Cupra|Born|Born|2021|Cupra Born
Cupra|Leon|Leon|2020|Cupra Leon Mk4;Cupra Leon Mk4 ST;Cupra Leon Mk4 Facelift
Cupra|Terramar|Terramar|2024|Cupra Terramar
Kia|EV6|EV6|2021|Kia EV6
Kia|EV3|EV3|2024|Kia EV3
Kia|EV9|EV9|2023|Kia EV9
Kia|XCeed|XCeed|2019|Kia XCeed
Kia|Niro (2022+)|Niro|2022|Kia Niro (SG2)
Kia|Sportage (2021+)|Sportage|2022|Kia Sportage (NQ5)
Hyundai|Ioniq 5|IONIQ 5|2021|Hyundai Ioniq 5
Hyundai|Inster|INSTER|2024|Hyundai Inster
Hyundai|Tucson (2020+)|Tucson|2021|Hyundai Tucson (NX4)
Hyundai|i20 (2020+)|i20|2020|Hyundai i20 (BC3)
Hyundai|Kona (2023+)|Kona|2023|Hyundai Kona (SX2)
Dacia|Sandero (2021+)|Sandero|2021|Dacia Sandero III
Dacia|Jogger|Jogger|2021|Dacia Jogger
Dacia|Spring|Spring|2021|Dacia Spring
Dacia|Duster (2024+)|Duster|2024|Dacia Duster III
Dacia|Bigster|Bigster|2024|Dacia Bigster
Renault|Clio (2019+)|Clio|2019|Renault Clio V
Renault|Captur (2019+)|Captur|2020|Renault Captur II
Renault|Arkana|Arkana|2020|Renault Arkana
Renault|Austral|Austral|2022|Renault Austral
Renault|Megane E-Tech|Megane E-Tech|2022|Renault Mégane E-Tech
Renault|Scenic E-Tech|Scenic E-Tech|2024|Renault Scénic E-Tech
Renault|Rafale|Rafale|2024|Renault Rafale
Renault|Symbioz|Symbioz|2024|Renault Symbioz
Audi|A3 (2020+)|A3|2020|Audi A3 8Y
Audi|A6 (2018+)|A6|2018|Audi A6 C8
Audi|Q3 (2018+)|Q3|2019|Audi Q3 F3
Audi|Q4 e-tron|Q4 e-tron|2021|Audi Q4 e-tron
Audi|Q8|Q8|2018|Audi Q8
Audi|e-tron|e-tron|2019|Audi e-tron
BMW|i4|i4|2021|BMW i4
BMW|iX1|iX1|2022|BMW iX1
BMW|iX3|iX3|2021|BMW iX3
BMW|iX|iX|2021|BMW iX
BMW|1 Series (2019+)|1 Series|2019|BMW F40
BMW|3 Series (2019+)|3 Series|2019|BMW G20
BMW|5 Series (2017+)|5 Series|2017|BMW G30
BMW|2 Series Active Tourer (2021+)|2 Series|2021|BMW U06
Citroen|C5 Aircross|C5 Aircross|2018|Citroën C5 Aircross
Citroen|C5 X|C5 X|2021|Citroën C5 X
Vauxhall|Corsa (2019+)|Corsa|2020|Opel Corsa F
Vauxhall|Mokka (2020+)|Mokka|2021|Opel Mokka B
Vauxhall|Astra (2021+)|Astra|2022|Opel Astra L
Vauxhall|Grandland|Grandland|2018|Opel Grandland
Peugeot|508 (2018+)|508|2018|Peugeot 508 II
SEAT|Arona|Arona|2017|SEAT Arona
SEAT|Ateca|Ateca|2016|SEAT Ateca
SEAT|Tarraco|Tarraco|2018|SEAT Tarraco
SEAT|Leon (2020+)|Leon|2020|SEAT Leon Mk4
Volkswagen|Golf (2020+)|Golf|2020|Volkswagen Golf VIII
Volkswagen|ID.3|ID.3|2020|Volkswagen ID.3
Volkswagen|ID.4|ID.4|2020|Volkswagen ID.4
Volkswagen|T-Cross|T-Cross|2019|Volkswagen T-Cross
Volkswagen|Taigo|Taigo|2021|Volkswagen Taigo
Volkswagen|Tiguan (2024+)|Tiguan|2024|Volkswagen Tiguan III
SKODA|Enyaq|Enyaq|2020|Škoda Enyaq
SKODA|Kamiq|Kamiq|2019|Škoda Kamiq
SKODA|Octavia (2020+)|Octavia|2020|Škoda Octavia IV
SKODA|Scala|Scala|2019|Škoda Scala
Lexus|NX (2021+)|NX|2021|Lexus NX (AZ20)
Lexus|UX|UX|2018|Lexus UX
MG|ZS (2020+)|ZS|2020|MG ZS EV
MG|HS|HS|2019|MG HS;MG EHS
MG|MG4|MG4|2022|MG4 EV
Mercedes-Benz|CLA Class (2019+)|CLA|2019|Mercedes-Benz C118
Mercedes-Benz|EQA|EQA|2021|Mercedes-Benz EQA
Mercedes-Benz|EQB|EQB|2021|Mercedes-Benz EQB
Mercedes-Benz|EQE|EQE|2022|Mercedes-Benz EQE
Mercedes-Benz|GLA Class (2020+)|GLA|2020|Mercedes-Benz H247
Mercedes-Benz|GLB|GLB|2019|Mercedes-Benz X247
Mercedes-Benz|GLC Class (2022+)|GLC|2022|Mercedes-Benz X254
Mercedes-Benz|A Class (2018+)|A|2018|Mercedes-Benz W177
Mercedes-Benz|C Class (2021+)|C|2021|Mercedes-Benz W206
Mercedes-Benz|E Class (2023+)|E|2023|Mercedes-Benz W214
Mercedes-Benz|Vito|Vito|2014|Mercedes-Benz Vito (W447)
Nissan|Ariya|Ariya|2022|Nissan Ariya
Nissan|Juke (2019+)|Juke|2020|Nissan Juke (F16)
Nissan|Qashqai (2021+)|Qashqai|2021|Nissan Qashqai (J12)
Nissan|X-Trail (2022+)|X-Trail|2022|Nissan X-Trail (T33)
Toyota|C-HR (2023+)|C-HR|2023|Toyota C-HR (AX20)
Toyota|Camry|Camry|2019|Toyota Camry (XV70)
Toyota|Corolla (2019+)|Corolla|2019|Toyota Corolla (E210)
Toyota|Corolla Cross|Corolla Cross|2022|Toyota Corolla Cross
Toyota|Prius (2023+)|Prius|2023|Toyota Prius (XW60)
Toyota|RAV4 (2019+)|RAV4|2019|Toyota RAV4 (XA50)
Toyota|Yaris (2020+)|Yaris|2020|Toyota Yaris (XP210)
Toyota|Yaris Cross|Yaris Cross|2021|Toyota Yaris Cross
Toyota|bZ4X|bZ4X|2022|Toyota bZ4X
Alfa Romeo|Tonale|Tonale|2022|Alfa Romeo Tonale
BYD|Atto 3|Atto 3|2022|BYD Atto 3
BYD|Dolphin|Dolphin|2023|BYD Dolphin
BYD|Seal|Seal|2023|BYD Seal
BYD|Seal U|Seal U|2023|BYD Seal U
DS|DS 4 (2021+)|DS4|2021|DS 4 (2021)
DS|DS 7|DS7 Crossback|2018|DS 7 Crossback
Fiat|500e|500e|2020|Fiat 500e
Ford|Kuga (2019+)|Kuga|2020|Ford Kuga (third generation)
Ford|Mustang Mach-E|Mustang Mach-E|2020|Ford Mustang Mach-E
Ford|Puma (2019+)|Puma|2019|Ford Puma (2019)
Ford|Tourneo Connect|Tourneo Connect|2014|Ford Tourneo Connect
Jaecoo|7|7|2024|Jaecoo 7
Jeep|Avenger|Avenger|2023|Jeep Avenger
Jeep|Compass (2017+)|Compass|2017|Jeep Compass (MP)
Mazda|CX-30|CX-30|2019|Mazda CX-30
Mazda|CX-60|CX-60|2022|Mazda CX-60
Polestar|2|2|2020|Polestar 2
Porsche|Taycan|Taycan|2019|Porsche Taycan
Volvo|C40|C40|2021|Volvo C40
Volvo|EX30|EX30|2023|Volvo EX30
Volvo|XC40|XC40|2018|Volvo XC40
Citroen|Berlingo (2018+)|Berlingo|2018|Citroën Berlingo III
Peugeot|Rifter|Rifter|2018|Peugeot Rifter
Renault|Kangoo (2021+)|Kangoo|2021|Renault Kangoo III
Land Rover|Defender (2020+)|Defender|2020|Land Rover Defender (L663)
Land Rover|Range Rover Evoque (2019+)|Range Rover Evoque|2019|Range Rover Evoque (L551)
Lynk & Co|01|01|2020|Lynk & Co 01
MINI|Countryman (2024+)|Countryman|2024|Mini Countryman (U25)
Mitsubishi|Colt (2023+)|Colt|2023|Mitsubishi Colt (2023)
"""
S = requests.Session()
S.headers["User-Agent"] = "estudio-trafico/0.1 (python-requests)"


def clases():
    extra = RAIZ / "clases_extra.txt"
    texto = CLASES + (extra.read_text(encoding="utf-8") if extra.exists() else "")
    return [dict(zip(("marca", "modelo", "anuncio", "desde", "cats"), l.split("|"))) for l in texto.strip().splitlines()]


def pedir(url, **k):
    for i in range(12):
        try:
            r = S.get(url, timeout=30, **k)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            espera = int(r.headers.get("Retry-After") or 5) + 2 * i
        except (requests.RequestException, ValueError):
            espera = 3 + 2 * i
        time.sleep(min(espera, 60))
    return None


def api(**k):
    time.sleep(0.5)
    r = pedir(API, params=k | {"action": "query", "format": "json"})
    return r.json() if r else {}


def lista():
    RAIZ.mkdir(parents=True, exist_ok=True)
    destino = RAIZ / "lista.csv"
    hechas = {(r["marca"], r["modelo"]) for r in csv.DictReader(open(destino, encoding="utf-8"))} if destino.exists() else set()
    nuevo = not destino.exists()
    with open(destino, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["marca", "modelo", "titulo", "url", "autor", "licencia"])
        for c in clases():
            if (c["marca"], c["modelo"]) in hechas:
                continue
            vistos, cola, filas = set(), [(x, 0) for x in c["cats"].split(";")], []
            while cola and len(filas) < MAX:
                cat, nivel = cola.pop(0)
                paginas, sigue = [], {}
                while len(paginas) < 200:
                    j = api(generator="categorymembers", gcmtitle="Category:" + cat, gcmtype="file|subcat", gcmlimit=50,
                            prop="imageinfo", iiprop="url|extmetadata", iiurlwidth=330,
                            iiextmetadatafilter="Artist|LicenseShortName", **sigue)
                    paginas += j.get("query", {}).get("pages", {}).values()
                    sigue = j.get("continue")
                    if not sigue:
                        break
                for p in paginas:
                    t = p["title"]
                    if t in vistos or EXCLUIR.search(t):
                        continue
                    vistos.add(t)
                    if t.startswith("Category:"):
                        if nivel < 2:
                            cola.append((t[9:], nivel + 1))
                    elif (ii := p.get("imageinfo")) and ii[0].get("thumburl"):
                        em = ii[0].get("extmetadata", {})
                        autor = re.sub(r"<[^>]+>", "", em.get("Artist", {}).get("value", "")).strip()[:80]
                        filas.append([c["marca"], c["modelo"], t, ii[0]["thumburl"], autor, em.get("LicenseShortName", {}).get("value", "")])
            w.writerows(filas[:MAX])
            f.flush()
            print(f"{c['marca']} {c['modelo']}: {len(filas[:MAX])}", flush=True)


def fotos():
    (RAIZ / "img").mkdir(parents=True, exist_ok=True)
    filas = list(csv.DictReader(open(RAIZ / "lista.csv", encoding="utf-8")))
    # Por turnos entre modelos, para que todos tengan fotos aunque se interrumpa
    turno, orden = {}, []
    for i, r in enumerate(filas):
        k = turno[r["modelo"], r["marca"]] = turno.get((r["modelo"], r["marca"]), -1) + 1
        if k < MAX_FOTOS:
            orden.append((k, i, r))
    orden.sort(key=lambda x: x[:2])
    t0, n = time.time(), 0
    def una(x):
        _, i, r = x
        d = RAIZ / "img" / f"{i:05}.jpg"
        if d.exists():
            return 0
        x = pedir(r["url"])
        if x:
            d.write_bytes(x.content)
        time.sleep(0.05)
        return int(x is not None)

    with ThreadPoolExecutor(2) as ex:  # dos conexiones: suficiente sin abusar del servidor
        for v, ok in enumerate(ex.map(una, orden)):
            n += ok
            if (v + 1) % 500 == 0:
                print(f"{v + 1}/{len(orden)}  {n / (time.time() - t0):.1f} fotos/s", flush=True)
    print("fin", n, flush=True)


if __name__ == "__main__":
    {"lista": lista, "fotos": fotos}[sys.argv[1]]()
