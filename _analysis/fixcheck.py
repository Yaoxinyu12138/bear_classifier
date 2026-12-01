import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import requests, torch
from PIL import Image
from fastbook import search_images_serpapi
from torchvision import models

key = "34c74834392c44e865aa769d1fbdae34433bf0fe63fd96793779f81abb876a62"
w = models.ResNet18_Weights.IMAGENET1K_V1
m = models.resnet18(weights=w).eval()
tf = w.transforms()
cats = w.meta["categories"]
bear_idx = [i for i, c in enumerate(cats) if any(k in c.lower() for k in ["bear", "teddy"])]
out = Path("_analysis/fix_check")


def audit(q):
    res = search_images_serpapi(q, key=key, max_images=24)
    d = out / q.replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    ok = 0
    tops = []
    for i, u in enumerate(res):
        try:
            r = requests.get(u, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200 or len(r.content) < 3000:
                continue
            p = d / f"{i}.img"
            p.write_bytes(r.content)
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        ok += 1
        with torch.no_grad():
            pr = torch.softmax(m(tf(im).unsqueeze(0)), 1)[0]
        bp = 0.0
        for j in bear_idx:
            bp += float(pr[j])
        tops.append((cats[pr.argmax().item()], round(bp, 2)))
    bears = [t for t in tops if t[1] >= 0.5]
    print("QUERY", repr(q), "urls", len(res), "downloaded", ok,
          "bear>=0.5", len(bears), f"({len(bears)/max(ok,1):.0%})")
    print("  samples:", tops[:10])


audit("black bear")
audit("teddy bear")
