import sys, tempfile
from pathlib import Path
from importlib.metadata import version
from PIL import Image, ImageDraw, ImageFont
from raganything.parser import PaddleOCRParser
font = ImageFont.load_default(size=44); pages = []
for text in ("Lease agreement", "Monthly rent", "Notice period"):
    p = Image.new("1", (1000, 400), 1); ImageDraw.Draw(p).text((100, 150), text, fill=0, font=font); pages.append(p)
tif = Path(tempfile.mkdtemp()) / "lease.tif"
pages[0].save(tif, save_all=True, append_images=pages[1:], compression="group4")
out = PaddleOCRParser().parse_image(tif)
print("RESULT paddleocr", version("paddleocr"), [(b["page_idx"], b["text"]) for b in out])
