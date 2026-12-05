"""Tests for the colorization data pipeline. CPU only, a few seconds; fake images, no download.

    python -m unittest discover -s tests -p test_colorization_dataset.py -v
"""
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from src.data.colorization_dataset import (
    ColorizationDataset, build_cache, cache_path, check_disjoint, geometric_transform, make_loader,
)
from src.data.colorization_source import (
    ROOT, exclusion_summary, image_id, is_grayscale, load_config, read_splits,
)

SIZE, RESIZE = 32, 36


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")  # lossless, so "exact gray" stays exact
    return buffer.getvalue()


def random_color_image(seed, w=60, h=48):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


def two_tone_image(w=64, h=64):
    """Left half dark blue, right half bright yellow: L and b rise together, pixel by pixel."""
    pixels = np.zeros((h, w, 3), dtype=np.uint8)
    pixels[:, : w // 2] = (20, 30, 140)
    pixels[:, w // 2:] = (250, 230, 40)
    return Image.fromarray(pixels, "RGB")


class FakeSource:
    """Mimics a Hugging Face dataset: every access returns a freshly decodable image."""

    def __init__(self, images, labels):
        self.items = [png_bytes(im) for im in images]
        self.labels = labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return {"image": {"bytes": self.items[index]}, "label": self.labels[index]}


def make_fixture(tmp: Path):
    train_images = [two_tone_image()] + [random_color_image(i) for i in range(1, 8)]
    train_images[2] = random_color_image(2).convert("L")                       # stored as grayscale
    test_images = [random_color_image(100 + i) for i in range(5)]
    gray = np.asarray(random_color_image(103))[..., :1].repeat(3, axis=2)
    test_images[3] = Image.fromarray(gray, "RGB")                              # RGB but R == G == B
    sources = {"train": FakeSource(train_images, [i % 3 for i in range(8)]),
               "test": FakeSource(test_images, [i % 3 for i in range(5)])}
    rows = []
    for i in range(8):  # like the real file: `id` restarts at 0 in each source, file names are unique
        rows.append({"partition": "train" if i < 5 else "validation", "split": "train", "index": i, "id": i,
                     "file_name": f"Bird_{i}_train.jpg", "label": i % 3})
    for i in range(5):
        rows.append({"partition": "test", "split": "test", "index": i, "id": i,
                     "file_name": f"Bird_{i}_test.jpg", "label": i % 3})
    pd.DataFrame(rows).to_csv(tmp / "splits.csv", index=False)
    cfg = load_config(overrides={
        "splits": str(tmp / "splits.csv"), "output_dir": str(tmp / "out"),
        "excluded_csv": str(tmp / "out" / "excluded_grayscale.csv"),
        "image_size": SIZE, "resize_size": RESIZE,
        "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False},
    }, root=str(tmp / "work"))
    return cfg, sources


class FixtureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg, self.sources = make_fixture(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def dataset(self, split, **kwargs):
        return ColorizationDataset(split, self.cfg, self.sources, verbose=False, **kwargs)


class DatasetTest(FixtureTest):
    def test_item_keys_shapes_and_ranges(self):
        for split in ("train", "validation", "test"):
            item = self.dataset(split)[0]
            self.assertEqual(set(item), {"L", "ab", "id"})
            self.assertEqual(tuple(item["L"].shape), (1, SIZE, SIZE))
            self.assertEqual(tuple(item["ab"].shape), (2, SIZE, SIZE))
            self.assertIsInstance(item["id"], str)
            for key in ("L", "ab"):
                self.assertEqual(item[key].dtype, torch.float32)
                self.assertGreaterEqual(item[key].min().item(), -1.0)
                self.assertLessEqual(item[key].max().item(), 1.0)

    def test_grayscale_images_are_excluded_and_listed(self):
        ids = {split: self.dataset(split).ids for split in ("train", "validation", "test")}
        self.assertNotIn("Bird_2_train", ids["train"])      # mode L
        self.assertNotIn("Bird_3_test", ids["test"])        # RGB with R == G == B
        excluded = pd.read_csv(self.cfg["excluded_csv"])
        self.assertEqual(sorted(excluded["image_id"]), ["Bird_2_train", "Bird_3_test"])
        self.assertEqual(dict(zip(excluded["image_id"], excluded["mode"])), {"Bird_2_train": "L", "Bird_3_test": "RGB"})

    def test_counts_equal_splits_minus_excluded(self):
        sizes = {split: len(self.dataset(split)) for split in ("train", "validation", "test")}
        table = exclusion_summary(read_splits(self.cfg), pd.read_csv(self.cfg["excluded_csv"]))
        self.assertEqual(sizes, {"train": 4, "validation": 3, "test": 4})
        self.assertEqual(table["used"].to_dict(), sizes)

    def test_no_image_id_in_two_splits(self):
        ids = [set(self.dataset(split).ids) for split in ("train", "validation", "test")]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        check_disjoint(self.cfg)
        bad = pd.read_csv(self.cfg["splits"])
        bad.loc[bad["partition"] == "validation", "file_name"] = "Bird_0_train.jpg"
        bad.to_csv(self.cfg["splits"], index=False)
        with self.assertRaises(ValueError):
            check_disjoint(self.cfg)

    def test_val_alias(self):
        self.assertEqual(self.dataset("val").ids, self.dataset("validation").ids)

    def test_eval_is_deterministic_and_train_is_augmented(self):
        val = self.dataset("validation")
        self.assertTrue(torch.equal(val[0]["ab"], val[0]["ab"]))
        torch.manual_seed(0)
        train = self.dataset("train")
        self.assertFalse(all(torch.equal(train[1]["ab"], train[1]["ab"]) for _ in range(5)))

    def test_augmentation_is_geometric_only(self):
        allowed = (T.RandomResizedCrop, T.RandomHorizontalFlip, T.CenterCrop)
        for train in (True, False):
            for step in geometric_transform(self.cfg, train).transforms:
                self.assertIsInstance(step, allowed)
        self.assertIsInstance(self.dataset("test").transform.transforms[0], T.CenterCrop)

    def test_L_and_ab_come_from_the_same_pixels(self):
        # Two-tone image: bright pixels are yellow (b > 0), dark pixels are blue (b < 0). After any
        # crop or flip that is still true pixel by pixel only if L and ab were cropped together.
        train = self.dataset("train")
        self.assertEqual(train.ids[0], "Bird_0_train")
        torch.manual_seed(1)
        for _ in range(10):
            item = train[0]
            L, b = item["L"][0], item["ab"][1]
            # Pixels on the color boundary are blended by the resize; the thresholds keep only
            # pixels that are mostly one color (yellow L ~ 91 -> 0.8, blue L ~ 16 -> -0.7).
            bright, dark = L > 0.6, L < -0.45
            self.assertTrue(bright.any() or dark.any())
            if bright.any():
                self.assertGreater(b[bright].min().item(), 0.2)
            if dark.any():
                self.assertLess(b[dark].max().item(), -0.2)

    def test_loader_batches(self):
        batch = next(iter(make_loader("validation", self.cfg, sources=self.sources)))
        self.assertEqual(tuple(batch["L"].shape), (3, 1, SIZE, SIZE))
        self.assertEqual(tuple(batch["ab"].shape), (3, 2, SIZE, SIZE))
        self.assertEqual(len(batch["id"]), 3)


class CacheTest(FixtureTest):
    def test_cache_matches_raw(self):
        for split in ("train", "validation", "test"):
            path = build_cache(self.cfg, split, self.sources, num_workers=0)
            self.assertEqual(path, cache_path(self.cfg, split))
            cached = self.dataset(split, augment=False, use_cache=True)
            raw = self.dataset(split, augment=False, use_cache=False)
            self.assertIsNotNone(cached.images)
            self.assertEqual(cached.images.dtype, torch.uint8)
            self.assertEqual(cached.ids, raw.ids)
            for i in range(len(raw)):
                self.assertTrue(torch.equal(cached[i]["L"], raw[i]["L"]))
                self.assertTrue(torch.equal(cached[i]["ab"], raw[i]["ab"]))

    def test_stale_cache_is_rejected(self):
        build_cache(self.cfg, "validation", self.sources, num_workers=0)
        pd.DataFrame([{"image_id": "Bird_5_train", "partition": "validation", "split": "train", "index": 5,
                       "label": 2, "mode": "L", "max_channel_diff": 0}]).to_csv(self.cfg["excluded_csv"], index=False)
        with self.assertRaises(ValueError):
            self.dataset("validation", use_cache=True)


class GrayscaleRuleTest(unittest.TestCase):
    def test_rule(self):
        self.assertTrue(is_grayscale("L", 0))
        self.assertTrue(is_grayscale("RGB", 0))
        self.assertFalse(is_grayscale("RGB", 4))
        self.assertTrue(is_grayscale("RGB", 4, tolerance=8))

    def test_image_id(self):
        self.assertEqual(image_id("Western_Gull_0002_54825.jpg"), "Western_Gull_0002_54825")


class RealSplitTest(unittest.TestCase):
    """Checks on the committed split and exclusion list (no images needed)."""

    def setUp(self):
        self.cfg = load_config()
        self.splits = read_splits(self.cfg)

    def test_partition_sizes(self):
        self.assertEqual(self.splits["partition"].value_counts().to_dict(),
                         {"train": 5092, "validation": 899, "test": 5794})

    def test_partitions_are_disjoint(self):
        check_disjoint(self.cfg)

    @unittest.skipUnless((ROOT / "outputs/colorization/excluded_grayscale.csv").is_file(), "exclusion list not built")
    def test_used_counts(self):
        excluded = pd.read_csv(self.cfg["excluded_csv"])
        self.assertTrue(set(excluded["image_id"]) <= set(self.splits["image_id"]))
        table = exclusion_summary(self.splits, excluded)
        self.assertEqual(table["used"].to_dict(), {"train": 5088, "validation": 899, "test": 5790})


if __name__ == "__main__":
    unittest.main()
