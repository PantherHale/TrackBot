# make_icon.py — draws the TrackBot app icon (trackbot/dashboard/app.ico): a dark tile with
# an amber racing-line loop and a car dot. Run once; the desktop shortcut uses the .ico.
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "dashboard" / "app.ico"
S = 256
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([8, 8, S - 8, S - 8], radius=52, fill=(25, 25, 27, 255), outline=(60, 60, 64, 255), width=4)
# road + racing line: a rounded loop
d.rounded_rectangle([52, 78, S - 52, S - 78], radius=48, outline=(58, 58, 62, 255), width=26)
d.rounded_rectangle([52, 78, S - 52, S - 78], radius=48, outline=(229, 165, 75, 255), width=8)
# the car
d.ellipse([S - 52 - 22, 120 - 22 + 8, S - 52 + 22, 120 + 22 + 8], fill=(237, 237, 237, 255))
img.save(OUT, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print(OUT)
