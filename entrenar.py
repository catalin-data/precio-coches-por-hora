"""Entrena el clasificador de modelo + ano con fotos degradadas como las de una camara de trafico.

Uso: python entrenar.py [--epocas 8] [--red convnext_tiny] [--prueba-velocidad]
Guarda modelos/ultimo.pt (reanudable) y modelos/mejor.pt (segun validacion).
"""
import argparse
import csv
import io
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw, ImageFile, ImageFont
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True  # algunas imagenes de la DGT llegan sin los ultimos bytes
RAIZ = pathlib.Path(__file__).parent
PREP = RAIZ / "datos" / "prep"
MODELOS = RAIZ / "modelos"
TAM = 128
LADO = 144  # igual que en preparar.py
ANOS = [2006, 2009, 2012, 2015, 2018]  # inicio de cada tramo de matriculacion
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def leer_clases():
    """Las 404 clases de DVM y, si se han preparado, las de coches recientes (preparar_extra.py)."""
    f = PREP / "clases_todas.json"
    return json.loads((f if f.exists() else PREP / "clases.json").read_text(encoding="utf-8"))


def cargar_ampliando(m, e, n_clases):
    """Carga pesos de un modelo con menos clases: conserva su salida y deja nuevas las que faltan."""
    est, prop = dict(e["modelo"]), m.state_dict()
    for k in [k for k in est if k.startswith("classifier.2.")]:
        viejo, nuevo = est[k], prop[k].clone() * 0.1
        n0 = len(viejo) - len(ANOS)
        nuevo[:n0], nuevo[n_clases:] = viejo[:n0], viejo[n0:]
        est[k] = nuevo
    m.load_state_dict(est)


def tramo(ano):
    return max(i for i, a in enumerate(ANOS) if ano >= a)


class Fotos(Dataset):
    def __init__(self, particion, solo=None, repetir_x=1):
        self.filas, self.bins, self.descartadas = [], {}, 0
        for c in sorted(PREP.glob(solo or "parte_*.csv")):
            datos = np.memmap(c.with_suffix(".bin"), np.uint8, "r")
            with open(c, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["particion"] == particion:
                        # En algunas fotos de DVM el recorte automatico perdio el coche
                        m = int(r["pos"]) + int(r["tam"])
                        fondo = np.unpackbits(datos[m:m + LADO * LADO // 8]).mean()
                        if fondo > 0.85:
                            self.descartadas += 1
                            continue
                        # Las clases recientes tienen menos fotos: se repiten para equilibrar
                        self.filas += [(c.with_suffix(".bin"), int(r["pos"]), int(r["tam"]), int(r["clase"]),
                                        tramo(int(r["ano"])), int(r["ano"]))] * (repetir_x if c.stem == "parte_x" else 1)

    def __len__(self):
        return len(self.filas)

    def __getitem__(self, i):
        ruta, pos, tam, clase, tr, ano = self.filas[i]
        if ruta not in self.bins:
            self.bins[ruta] = open(ruta, "rb")
        f = self.bins[ruta]
        f.seek(pos)
        im = np.array(Image.open(io.BytesIO(f.read(tam))))
        bits = np.frombuffer(f.read(LADO * LADO // 8), np.uint8)
        fondo = np.unpackbits(bits).reshape(LADO, LADO, 1) * 255
        return torch.from_numpy(np.concatenate([im, fondo], 2)).permute(2, 0, 1), clase, tr, ano


def _u(n, a, b, d, g=None):
    return torch.empty(n, 1, 1, 1, device=d).uniform_(a, b, generator=g)


_banco = {}


def banco(d):
    """Fondos reales recortados de las camaras y rotulos de hora como los que sobreimprime la DGT."""
    if d.type not in _banco:
        rnd = np.random.default_rng(11)
        rutas = sorted((RAIZ / "datos" / "frames").rglob("*.jpg"))
        # Mitad de los fondos de noche, en cuanto haya imagenes nocturnas
        noche = [r for r in rutas if not "075000" < r.stem.split("_")[1] < "181500"]
        dia = [r for r in rutas if r not in set(noche)]
        k = min(200, len(noche))
        rutas = [noche[i] for i in rnd.permutation(len(noche))[:k]] + [dia[i] for i in rnd.permutation(len(dia))[:400 - k]]
        fondos = []
        for r in rutas:
            im = Image.open(r).convert("RGB")
            for _ in range(1600 // len(rutas) + 1):
                l = int(rnd.integers(45, 200))
                x, y = int(rnd.integers(0, im.width - l)), int(rnd.integers(im.height // 4, im.height - l))
                fondos.append(np.array(im.crop((x, y, x + l, y + l)).resize((TAM, TAM), Image.BILINEAR)))
        textos = []
        for _ in range(64):
            t = Image.new("L", (TAM, TAM))
            fecha = f"{rnd.integers(1, 29):02}-{rnd.integers(1, 13):02}-2026 {rnd.integers(0, 24):02}:{rnd.integers(0, 60):02}"
            ImageDraw.Draw(t).text((int(rnd.integers(-120, 60)), int(rnd.integers(20, 105))), fecha, fill=255,
                                   font=ImageFont.load_default(int(rnd.integers(18, 34))), stroke_width=1)
            textos.append(np.array(t))
        _banco[d.type] = (torch.from_numpy(np.stack(fondos)).permute(0, 3, 1, 2).to(d),
                          torch.from_numpy(np.stack(textos))[:, None].to(d))
    return _banco[d.type]


def mover(t, vx, vy, k=12):
    """Estela de movimiento: media de k copias a lo largo del vector (vx, vy), en fraccion del recorte."""
    n = len(t)
    base = torch.eye(2, 3, device=t.device).expand(n, 2, 3)
    suma = 0
    for q in torch.linspace(-0.5, 0.5, k).tolist():
        th = base.clone()
        th[:, 0, 2], th[:, 1, 2] = 2 * q * vx.view(n), 2 * q * vy.view(n)
        suma = suma + F.grid_sample(t, F.affine_grid(th, t.shape, align_corners=False),
                                    padding_mode="zeros", align_corners=False)
    return suma / k


def degradar(x, g=None, res=None, noche=None, estela=None):
    """x: RGB + mascara de fondo, float [0,1] en GPU. Simula el recorte de una camara de trafico.

    noche: None = 40 % de escenas nocturnas al azar; 0 o 1 = ninguna o todas.
    estela: largo fijo del rastro (fraccion del recorte); None = al azar, larga de noche y corta de dia."""
    n, d = len(x), x.device
    fondos, textos = banco(d)
    # Coche: escala, giro y cizalla (camara elevada, calzada en diagonal), desplazamiento, espejo
    esc, asp = _u(n, 0.8, 1.2, d, g).view(n), _u(n, 0.85, 1.18, d, g).view(n)
    ang, ciz = _u(n, -0.4, 0.4, d, g).view(n), _u(n, -0.3, 0.3, d, g).view(n)
    esp = (torch.rand(n, device=d, generator=g) < 0.5).float() * 2 - 1
    A = torch.stack([torch.stack([ang.cos(), -ang.sin()], 1), torch.stack([ang.sin(), ang.cos()], 1)], 1)
    S = torch.zeros(n, 2, 2, device=d)
    S[:, 0, 0], S[:, 0, 1], S[:, 1, 1] = esc * asp * esp, ciz, esc / asp
    th = torch.cat([S @ A, torch.cat([_u(n, -.1, .1, d, g), _u(n, -.1, .1, d, g)], 1).view(n, 2, 1)], 2)
    coche = torch.cat([x[:, :3], 1 - F.max_pool2d(x[:, 3:], 3, 1, 1)], 1)
    coche = F.grid_sample(coche, F.affine_grid(th, (n, 4, TAM, TAM), align_corners=False),
                          padding_mode="zeros", align_corners=False)
    alfa = coche[:, 3:]
    # Fondo: casi siempre calzada real de las camaras; a veces textura lisa
    f = fondos[torch.randint(len(fondos), (n,), device=d, generator=g)].float() / 255
    liso = (_u(n, 0.08, 0.75, d, g) + 0.07 * F.interpolate(
        torch.randn(n, 1, 12, 12, device=d, generator=g), (TAM, TAM), mode="bilinear")).clamp(0, 1)
    f = torch.where(_u(n, 0, 1, d, g) < 0.15, liso.expand(-1, 3, -1, -1), f)
    esn = (_u(n, 0, 1, d, g) < (0.4 if noche is None else noche)).float()
    coche = torch.cat([coche[:, :3] * (1 - esn * _u(n, 0.05, 0.7, d, g)), alfa], 1)
    # Un fondo de dia en una escena nocturna se oscurece; uno que ya es de noche se deja
    brillo = f.mean((1, 2, 3), keepdim=True)
    f = f * (1 - esn * (brillo > 0.25).float() * _u(n, 0.15, 0.7, d, g))
    # De noche la camara expone mas tiempo y el coche sale movido
    largo = torch.where(esn > 0, _u(n, 0, 0.32, d, g), _u(n, -0.15, 0.08, d, g).clamp_min(0))
    if estela is not None:
        largo = torch.full_like(largo, estela)
    rumbo = _u(n, -1.2, 1.2, d, g)
    vx, vy = largo * rumbo.cos(), largo * rumbo.sin()
    mov = mover(torch.cat([coche[:, :3] * alfa, alfa], 1), vx, vy)
    alfa = mov[:, 3:]
    coche = mov[:, :3] / alfa.clamp_min(1e-3)
    # Luz propia del coche respecto al fondo, y despues luz comun de la escena
    x = (coche[:, :3].clamp(1e-4, 1) ** _u(n, 0.7, 1.5, d, g) * _u(n, 0.6, 1.15, d, g)) * alfa + f * (1 - alfa)
    x = x.clamp(1e-4, 1) ** _u(n, 0.7, 1.5, d, g) * _u(n, 0.5, 1.25, d, g)
    x = x * (1 + 0.05 * torch.randn(n, 3, 1, 1, device=d, generator=g))
    luma = x.mean(1, keepdim=True)
    x = luma + (x - luma) * _u(n, 0.2, 1.2, d, g)
    # Faros y pilotos encendidos: 1-2 pares de destellos blancos o rojos sobre el coche
    eje = torch.linspace(0, 1, TAM, device=d)
    yy, xx = eje.view(1, 1, -1, 1), eje.view(1, 1, 1, -1)
    cy, cx, sep = _u(n, 0.45, 0.65, d, g), _u(n, 0.4, 0.6, d, g), _u(n, 0.1, 0.32, d, g)
    sig, inc = _u(n, 0.015, 0.09, d, g), _u(n, -0.25, 0.25, d, g)
    foco = sum(torch.exp(-((xx - cx - q * sep) ** 2 + (yy - cy - q * sep * inc) ** 2) / (2 * sig ** 2)) for q in (-1, 1))
    rojo = (_u(n, 0, 1, d, g) < 0.5).float()
    tinte = torch.cat([torch.ones_like(rojo), 1 - 0.85 * rojo, 1 - 0.8 * rojo], 1)
    con = (_u(n, 0, 1, d, g) < 0.15 + 0.65 * esn).float() * _u(n, 0.2, 1.3, d, g)
    # Los focos saturan el sensor: su estela sigue siendo brillante
    x = x + mover(foco, vx, vy) * tinte * con * (1 + 8 * largo)
    # Rotulo de fecha y hora sobreimpreso
    t = textos[torch.randint(len(textos), (n,), device=d, generator=g)].float() / 255
    t = t * (_u(n, 0, 1, d, g) < 0.15)
    x = x * (1 - t) + 0.95 * t
    # Resolucion de camara: grupos de 8 con el mismo tamano efectivo
    trozos = []
    for q in x.split(8):
        r = res or int(torch.randint(32, TAM + 1, (1,), device=d, generator=g))
        if r < TAM:
            q = F.interpolate(F.interpolate(q, (r, r), mode="area"), (TAM, TAM), mode="bilinear")
        trozos.append(q)
    x = torch.cat(trozos)
    # Halos del realce de nitidez de la camara, y ruido
    x = x + (x - F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), 5, 1)) * _u(n, 0, 1.5, d, g)
    return (x + torch.randn(x.shape, device=d, generator=g) * _u(n, 0, 0.04, d, g)).clamp(0, 1)


def normalizar(x):
    return (x - MEDIA.to(x.device)) / DESV.to(x.device)


def crear(red, n_clases, pesos=True):
    m = getattr(torchvision.models, red)(weights="DEFAULT" if pesos else None)
    salida = n_clases + len(ANOS)
    if red.startswith("convnext"):
        m.classifier[2] = torch.nn.Linear(m.classifier[2].in_features, salida)
    elif red.startswith("resnet"):
        m.fc = torch.nn.Linear(m.fc.in_features, salida)
    else:
        m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, salida)
    return m


@torch.no_grad()
def evaluar(m, dl, n_clases, disp, res=None):
    m.eval()
    g = torch.Generator(disp).manual_seed(0)
    ok1 = ok5 = oka = n = 0
    for x, c, t, _ in dl:
        x, c, t = x.to(disp).float() / 255, c.to(disp), t.to(disp)
        s = m(normalizar(degradar(x, g, res)).to(memory_format=torch.channels_last))
        top = s[:, :n_clases].topk(5, 1).indices
        ok1 += (top[:, 0] == c).sum().item()
        ok5 += (top == c[:, None]).any(1).sum().item()
        oka += (s[:, n_clases:].argmax(1) == t).sum().item()
        n += len(c)
    return ok1 / n, ok5 / n, oka / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epocas", type=int, default=8)
    p.add_argument("--red", default="convnext_tiny")
    p.add_argument("--lote", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--desde", help="pesos de partida, p. ej. modelos/v1.pt")
    p.add_argument("--prueba-velocidad", action="store_true")
    a = p.parse_args()
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    clases = leer_clases()
    n_clases = len(clases)
    m = crear(a.red, n_clases).to(disp).to(memory_format=torch.channels_last)

    if a.desde:
        cargar_ampliando(m, torch.load(a.desde, map_location=disp, weights_only=True), n_clases)

    def paso(x, c, t):
        s = m(normalizar(degradar(x)).to(memory_format=torch.channels_last))
        return F.cross_entropy(s[:, :n_clases], c, label_smoothing=0.1) + 0.3 * F.cross_entropy(s[:, n_clases:], t)

    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)
    if a.prueba_velocidad:
        x = torch.rand(a.lote, 4, LADO, LADO, device=disp)
        c, t = torch.randint(0, n_clases, (a.lote,), device=disp), torch.randint(0, 5, (a.lote,), device=disp)
        for i in range(35):
            if i == 5:
                torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad(set_to_none=True)
            paso(x, c, t).backward()
            opt.step()
        torch.cuda.synchronize()
        print(f"{a.red}: {30 * a.lote / (time.time() - t0):.0f} fotos/s, "
              f"VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return

    MODELOS.mkdir(exist_ok=True)
    dl = DataLoader(Fotos("train", repetir_x=3), a.lote, shuffle=True, num_workers=3, drop_last=True,
                    pin_memory=True, persistent_workers=True)
    dv = DataLoader(Fotos("val"), 128, num_workers=1, persistent_workers=True)
    hay_x = (PREP / "parte_x.csv").exists()
    dx = DataLoader(Fotos("val", "parte_x.csv"), 128) if hay_x else None
    total = a.epocas * len(dl)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    ini, mejor = 0, 0.0
    if (MODELOS / "ultimo.pt").exists():
        e = torch.load(MODELOS / "ultimo.pt", map_location=disp, weights_only=True)
        if e["red"] == a.red and e["epocas"] == a.epocas:
            m.load_state_dict(e["modelo"]), opt.load_state_dict(e["opt"]), sch.load_state_dict(e["sch"])
            ini, mejor = e["epoca"], e["mejor"]
            print(f"reanudo en la epoca {ini + 1}", flush=True)
    for ep in range(ini, a.epocas):
        m.train()
        _banco.clear()  # fondos nuevos en cada epoca: incorpora lo ultimo recogido
        t0, suma = time.time(), 0.0
        for i, (x, c, t, _) in enumerate(dl):
            x = x.to(disp, non_blocking=True).float() / 255
            perdida = paso(x, c.to(disp, non_blocking=True), t.to(disp, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
            suma += perdida.detach()
            if (i + 1) % 300 == 0:
                print(f"  ep {ep + 1} {i + 1}/{len(dl)} perdida {suma.item() / (i + 1):.3f} "
                      f"{(i + 1) * a.lote / (time.time() - t0):.0f} fotos/s", flush=True)
        v1, v5, va = evaluar(m, dv, n_clases, disp)
        print(f"epoca {ep + 1}/{a.epocas} val: modelo top1 {v1:.1%} top5 {v5:.1%} ano {va:.1%} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        if hay_x:
            print("   coches recientes: top1 {:.1%} top5 {:.1%}".format(*evaluar(m, dx, n_clases, disp)[:2]), flush=True)
        es_mejor, mejor = v1 > mejor, max(mejor, v1)
        base = {"modelo": m.state_dict(), "red": a.red, "epocas": a.epocas, "epoca": ep + 1, "mejor": mejor,
                "clases": clases}
        torch.save(base | {"opt": opt.state_dict(), "sch": sch.state_dict()}, MODELOS / "ultimo.pt")
        if es_mejor:
            torch.save(base, MODELOS / "mejor.pt")


if __name__ == "__main__":
    main()
