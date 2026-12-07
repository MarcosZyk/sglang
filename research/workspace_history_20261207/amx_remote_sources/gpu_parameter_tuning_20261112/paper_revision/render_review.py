"""Render the review candidate and a compact all-page contact sheet."""
import sys, subprocess, json
from pathlib import Path
sys.path.insert(0,"/workspace/.cache/research_py")
from PIL import Image,ImageOps,ImageDraw
ROOT=Path("/workspace");R=ROOT/"reports/kda_system/gpu_parameter_tuning_20261112/paper_revision"
OUT=R/"pages";OUT.mkdir(exist_ok=True)
pdf=R/"build/main.pdf"
for p in OUT.glob("page-*.png"): p.unlink()  # only our own generated review images
subprocess.run(["pdftoppm","-r","120","-png",str(pdf),str(OUT/"page")],check=True)
pages=sorted(OUT.glob("page-*.png"))
for group in range((len(pages)+5)//6):
    part=pages[group*6:(group+1)*6]
    tiles=[]
    for p in part:
        im=Image.open(p).convert("RGB")
        im.thumbnail((475,660))
        tile=Image.new("RGB",(500,700),"#E5E9EC")
        tile.paste(im,((500-im.width)//2,27))
        ImageDraw.Draw(tile).text((15,8),p.stem,fill="#202B34")
        tiles.append(tile)
    sheet=Image.new("RGB",(1500,1400),"#E5E9EC")
    for i,im in enumerate(tiles):sheet.paste(im,((i%3)*500,(i//3)*700))
    sheet.save(OUT/f"contact-{group+1}.png")
print(json.dumps({"pages":len(pages),"rendered_dir":str(OUT),
                  "contact_sheets":len(list(OUT.glob("contact-*.png")))},indent=2))
