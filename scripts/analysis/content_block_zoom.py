import sys
from pathlib import Path
from PIL import Image, ImageDraw
c = Path(sys.argv[1]); stem = sys.argv[2]; out = sys.argv[3]
vs = sys.argv[4].split(","); cols = [tuple(x.split(":")) for x in sys.argv[5].split(",")]
W = 256
sheet = Image.new("RGB", (W * (len(cols) + 1), (W + 14) * len(vs)), "white")
d = ImageDraw.Draw(sheet)
for i, v in enumerate(vs):
    y = i * (W + 14)
    sheet.paste(Image.open(c / stem / "recon.png"), (0, y + 14)); d.text((2, y), f"recon | {v}", fill="black")
    for j, (g, w) in enumerate(cols, 1):
        ww = {"0.5": "1", "1": "2", "2": "3", "3": "4"}[w] if v == "dct" else w
        sheet.paste(Image.open(c / stem / f"{v}__w{ww}__{g}.png"), (j * W, y + 14)); d.text((j * W + 2, y), f"{g} w={ww}", fill="black")
sheet.save(out)
