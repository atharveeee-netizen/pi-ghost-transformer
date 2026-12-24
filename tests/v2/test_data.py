"""Loader tests on tiny synthetic folders that copy the layouts of the real datasets.

The real RAW-FABRID and Lusitano are not in the repository and are not downloaded by any test.
"""
import csv
import pathlib

import cv2
import numpy as np
import pytest

from webspi import data, lusitano, raw_fabrid
from webspi.metrics import image_level

SIDE, H, W = 16, 96, 128                     # 6 x 8 = 48 tiles per image at down=1
REPO = pathlib.Path(__file__).parents[2]


def texture(seed, h=H, w=W):
    return (np.random.default_rng(seed).random((h, w)) * 120 + 60).astype(np.uint8)


def write(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)


def make_raw(root, header=("Filename", "Fabric Origin", "Defect Area"), origins=("MillA", "MillA", "MillA", "MillB", "MillB", "MillB")):
    """Six images: 0-2 defective (a 24 x 24 mask square that touches 2 x 2 tiles), 3-5 defect-free."""
    names = [f"img_{i}.png" for i in range(6)]
    for i, n in enumerate(names):
        write(root / "images" / n, texture(i))
        if i < 3:
            mask = np.zeros((H, W), np.uint8); mask[16:40, 32:56] = 255        # tiles rows 1-2, cols 2-3 touched
            write(root / "masks" / n, mask)
    with open(root / raw_fabrid.METADATA, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header)
        for n, o in zip(names, origins):
            w.writerow([n, o, 576 if n in names[:3] else 0])
    return names


def test_raw_fabrid_tiles_labels_and_groups(tmp_path):
    make_raw(tmp_path)
    t = raw_fabrid.load(str(tmp_path), side=SIDE, down=1)
    assert len(t) == 6 * 48 and t.x.shape[1:] == (SIDE, SIDE) and 0 <= t.x.min() and t.x.max() <= 1
    assert len(np.unique(t.image)) == 6
    assert int(t.y.sum()) == 3 * 4 and set(t.image[t.y == 1]) == {0, 1, 2}        # 24 x 24 square touches 2 x 2 tiles
    assert set(t.fabric) == {"MillA", "MillB"} and set(t.fabric[t.image < 3]) == {"MillA"}


def test_raw_fabrid_halving_gives_half_size_tiles_of_the_same_scene(tmp_path):
    make_raw(tmp_path)
    t = raw_fabrid.load(str(tmp_path), side=SIDE, down=2)          # 48 x 64 pixels -> 3 x 4 tiles
    assert len(t) == 6 * 12 and int(t.y.sum()) > 0


def test_raw_fabrid_column_is_found_by_name_in_other_headers(tmp_path):
    make_raw(tmp_path, header=("image_name", "manufacturer", "area_px"))
    col, groups = raw_fabrid.read_groups(str(tmp_path))
    assert col == "manufacturer" and groups["img_0"] == "MillA" and groups["img_5"] == "MillB"


def test_raw_fabrid_ambiguous_or_wrong_column_is_an_error(tmp_path):
    make_raw(tmp_path, header=("Filename", "Fabric Origin", "Fabric Type"))
    with pytest.raises(ValueError, match="several columns"):
        raw_fabrid.read_groups(str(tmp_path))
    assert raw_fabrid.read_groups(str(tmp_path), "Fabric Type")[0] == "Fabric Type"
    with pytest.raises(ValueError, match="not in the header"):
        raw_fabrid.read_groups(str(tmp_path), "nope")


def test_raw_fabrid_without_a_fabric_column_falls_back_to_one_group(tmp_path):
    make_raw(tmp_path, header=("Filename", "Source", "Defect Area"))
    t = raw_fabrid.load(str(tmp_path), side=SIDE, down=1)
    assert set(t.fabric) == {"raw"} and len(np.unique(t.image)) == 6          # the caller must split by image


def test_raw_fabrid_image_missing_from_the_metadata_is_an_error(tmp_path):
    make_raw(tmp_path)
    write(tmp_path / "images" / "extra.png", texture(99))
    with pytest.raises(ValueError, match="not in"):
        raw_fabrid.load(str(tmp_path), side=SIDE, down=1)


def test_raw_fabrid_empty_mask_means_label_unknown(tmp_path):
    names = make_raw(tmp_path)
    write(tmp_path / "masks" / names[3], np.zeros((H, W), np.uint8))
    assert len(np.unique(raw_fabrid.load(str(tmp_path), side=SIDE, down=1).image)) == 5


def make_lusitano(root, n_train=5, n_good=3, kinds=("crack", "stain")):
    for i in range(n_train):
        write(root / "train" / "good" / f"t{i}.png", texture(i))
    for i in range(n_good):
        write(root / "test" / "good" / f"g{i}.png", texture(100 + i))
    for k, kind in enumerate(kinds):
        for i in range(2):
            write(root / "test" / kind / f"{kind}{i}.png", texture(200 + 10 * k + i))
        write(root / "ground_truth" / kind / f"{kind}0.png", texture(1))           # must not count as an image


def test_lusitano_split_and_weak_labels(tmp_path):
    make_lusitano(tmp_path)
    train, good, bad = lusitano.find_images(str(tmp_path))
    assert (len(train), len(good), len(bad)) == (5, 3, 4)
    t = lusitano.load(str(tmp_path), side=SIDE, down=1)
    assert len(t) == (5 + 3 + 4) * 48 and set(t.fabric) == {"train", "test"}
    assert t.y[t.fabric == "train"].sum() == 0                                   # nothing in training is defective
    assert t.y[t.fabric == "test"].sum() == 4 * 48                               # every tile of a defective image
    tr, te = data.leave_one_fabric_out(t, "test")
    assert (tr ^ te).all() and not (set(t.image[tr]) & set(t.image[te]))         # the split is by image


def test_lusitano_caps_and_seed(tmp_path):
    make_lusitano(tmp_path)
    t = lusitano.load(str(tmp_path), side=SIDE, down=1, train_images=2, test_images=1, tiles_per_train_image=3, seed=1)
    assert (t.fabric == "train").sum() == 2 * 3 and len(np.unique(t.image[t.fabric == "test"])) == 2   # 1 normal + 1 defective
    u = lusitano.load(str(tmp_path), side=SIDE, down=1, train_images=2, test_images=1, tiles_per_train_image=3, seed=1)
    assert (t.x == u.x).all()


def test_lusitano_image_score_is_the_worst_tile(tmp_path):
    make_lusitano(tmp_path)
    t = lusitano.load(str(tmp_path), side=SIDE, down=1)
    s = np.zeros(len(t)); s[np.flatnonzero(t.image == 7)[5]] = 3.0               # one tile of one image is odd
    yi, si, ids = image_level(t.y, s, t.image)
    assert si[ids == 7][0] == 3.0 and si.sum() == 3.0 and len(yi) == 12


def test_lusitano_wrong_layout_says_what_it_found(tmp_path):
    write(tmp_path / "train" / "good" / "a.png", texture(0))
    with pytest.raises(FileNotFoundError, match="1 train, 0 good test, 0 defective"):
        lusitano.load(str(tmp_path), side=SIDE, down=1)


def test_one_entry_point(tmp_path):
    make_lusitano(tmp_path)
    assert len(data.load("lusitano", str(tmp_path), side=SIDE, down=1)) == 12 * 48
    with pytest.raises(ValueError, match="unknown dataset"):
        data.load("mvtec", str(tmp_path))
    assert set(data.SOURCES) == {"aitex", "raw_fabrid", "lusitano"}


@pytest.mark.skipif(not (REPO / "data" / "aitex" / "Defect_images").is_dir(), reason="AITEX images not present")
def test_aitex_counts_are_the_documented_ones():
    """Regression: on Windows the old path test never matched, every defect image was read as normal and the
    loader returned 11,766 tiles with none defective."""
    t = data.load("aitex", str(REPO / "data" / "aitex"))
    assert (len(t), int(t.y.sum()), len(np.unique(t.image[t.y == 1]))) == (11634, 228, 60)
