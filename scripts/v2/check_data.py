"""Print what is really on disk for each dataset: images, tiles, defective tiles and images, per group.

    python scripts/v2/check_data.py                       # looks in data/aitex, data/raw_fabrid, data/lusitano
    python scripts/v2/check_data.py --raw-fabrid D:/raw   # another place

A dataset that is missing is not downloaded; the download page and the expected folder are printed instead.
Lusitano is only counted (file names and one image size), because its tiles do not fit in memory.
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import cv2
import numpy as np
from webspi import data, lusitano, raw_fabrid

MM = {"raw_fabrid": raw_fabrid.PIXELS_PER_MM}       # pixels per mm where the dataset states it


def tile_line(name, side, down):
    mm = f"{side * down / MM[name]:g} mm" if name in MM else "not stated"
    return f"tile {side} x {side} pixels after shrinking by {down}; on the fabric: {mm}"


def table(t):
    print(f"  {'group':<14}{'images':>8}{'tiles':>9}{'defective tiles':>17}{'defective images':>18}")
    for g in [*np.unique(t.fabric), None]:
        m = np.ones(len(t), bool) if g is None else t.fabric == g
        print(f"  {g or 'all':<14}{len(np.unique(t.image[m])):>8}{int(m.sum()):>9,}{int(t.y[m].sum()):>17,}"
              f"{len(np.unique(t.image[m & (t.y == 1)])):>18}")


def missing(name):
    s = data.SOURCES[name]
    print(f"  not found. Download: {s['page']} (licence: {s['licence']}). Expected folder: {s['folder']}/")


def main():
    p = argparse.ArgumentParser()
    for n in data.SOURCES:
        p.add_argument("--" + n.replace("_", "-"), default=data.SOURCES[n]["folder"])
    p.add_argument("--side", type=int, default=64)
    p.add_argument("--down-aitex", type=int, default=2)
    p.add_argument("--down-raw-fabrid", type=int, default=2)
    p.add_argument("--down-lusitano", type=int, default=2)
    a = p.parse_args()

    print("AITEX (development set)")
    if os.path.isdir(os.path.join(a.aitex, "Defect_images")):
        print(" ", tile_line("aitex", a.side, a.down_aitex)); table(data.load("aitex", a.aitex, side=a.side, down=a.down_aitex))
    else:
        missing("aitex")

    print("RAW-FABRID (primary confirmation set)")
    if os.path.isdir(os.path.join(a.raw_fabrid, "images")):
        path = os.path.join(a.raw_fabrid, raw_fabrid.METADATA)
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8-sig") as fh:
                print("  metadata columns:", next(csv.reader(fh)))
        col, _ = raw_fabrid.read_groups(a.raw_fabrid)
        print("  groups from column:", col or "NONE - split by source image and say so wherever the result appears")
        print(" ", tile_line("raw_fabrid", a.side, a.down_raw_fabrid))
        table(data.load("raw_fabrid", a.raw_fabrid, side=a.side, down=a.down_raw_fabrid))
    else:
        missing("raw_fabrid")

    print("Lusitano (secondary confirmation set; only the image is labelled)")
    if os.path.isdir(os.path.join(a.lusitano, "train")):
        train, good, bad = lusitano.find_images(a.lusitano)
        print(f"  files: {len(train):,} train, {len(good):,} test normal, {len(bad):,} test defective "
              f"(paper: Table 2 says 32,000 / 1,038 / 1,646; its text says 1,100 / 1,300; the page offers 6,000 train)")
        img = cv2.imread((train or good or bad)[0], 0)
        n = (img.shape[0] // a.down_lusitano // a.side) * (img.shape[1] // a.down_lusitano // a.side)
        print(f"  image size {img.shape[1]} x {img.shape[0]}, {n} tiles per image at down={a.down_lusitano}; {tile_line('lusitano', a.side, a.down_lusitano)}")
    else:
        missing("lusitano")


if __name__ == "__main__":
    main()
