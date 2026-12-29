"""离线检查。用仓库数值特征验证分组、留出隔离、路由和已发布预测。"""

from pathlib import Path
import sys
import unittest
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from layout import MODELS3, RESULTS3
from robust import KEYS, TRAIN, fit3, load3, predict3, take
from study import course
from run import preflight, counts
from soil_model import SHORT, ZH, rows


class SoilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full, _, cls.meta, cls.y, cls.text, cls.bank = course()
        cls.test = np.array([r["test_fold"] == "1" for r in cls.meta])
        cls.tr = np.flatnonzero(~cls.test)
        cls.model = load3(MODELS3 / "fold_1.npz")

    def test_groups_and_external_exclusions(self):
        preflight()
        self.assertEqual(len(self.full), 156)
        self.assertEqual(len(self.meta), 149)
        self.assertEqual(len({r["group"] for r in self.meta}), 149)
        for fold in range(1, 6):
            a = {r["group"] for r in self.full if int(r["test_fold"]) != fold}
            b = {r["group"] for r in self.full if int(r["test_fold"]) == fold}
            self.assertFalse(a & b)
            self.assertEqual(len(a) + len(b), 149)

    @threadpool_limits.wrap(limits=1)
    def test_no_test_image_or_label_in_fit(self):
        # 修改第一折留出标签和所有变换的每个特征，重训结果应完全相同。
        alt = {tag: {k: self.bank[tag][k].copy() for k in KEYS} for tag in TRAIN}
        labels = self.y.copy()
        labels[self.test] = (labels[self.test] + 1) % 5
        for block in alt.values():
            for arr in block.values():
                arr[self.test] = 123.456
        original = fit3(self.bank, self.y, self.tr, self.text)
        retrained = fit3(alt, labels, self.tr, self.text)
        self.assertEqual(set(original), set(retrained))
        for key in original:
            np.testing.assert_array_equal(retrained[key], original[key], err_msg=key)

    def test_invalid_training_indices(self):
        for indices in (
            np.r_[self.tr, self.tr[0]],
            self.tr[self.y[self.tr] != 0],
            np.r_[self.tr, -1],
            np.r_[self.tr, len(self.y)],
        ):
            with self.assertRaises(ValueError):
                fit3(self.bank, self.y, indices, self.text)

    @threadpool_limits.wrap(limits=1)
    def test_batch_and_row_order_have_no_effect(self):
        sample = take(self.bank["original"], np.flatnonzero(self.test)[:7])
        a = predict3(self.model, sample)
        b = predict3(self.model, take(sample, slice(None, None, -1)))
        c = predict3(self.model, take(sample, [0]))
        np.testing.assert_allclose(a, b[::-1], atol=1e-10)
        np.testing.assert_allclose(a[:1], c, atol=1e-10)
        self.assertEqual(a.shape, (7, 5))

    def test_grayscale_route_and_input_validation(self):
        sample = take(self.bank["gray"], self.test)
        a = predict3(self.model, sample, parts=True)
        self.assertTrue(np.all(a["gray"]))
        self.assertTrue(np.isfinite(a["z"]).all())
        np.testing.assert_array_equal(a["g"], a["z"])
        sample["hist"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            predict3(self.model, sample)

    @threadpool_limits.wrap(limits=1)
    def test_every_fold_score_and_class(self):
        pred = rows(RESULTS3 / "predictions.csv")
        self.assertEqual([r["id"] for r in pred], [r["id"] for r in self.meta])
        gold = np.array([[float(r["score_" + k]) for k in SHORT] for r in pred])
        out = np.zeros_like(gold)
        for fold in range(1, 6):
            choose = np.array([int(r["test_fold"]) == fold for r in self.meta])
            m = load3(MODELS3 / f"fold_{fold}.npz")
            self.assertEqual(int(m["n"]), int((~choose).sum()))
            out[choose] = predict3(m, take(self.bank["original"], choose))
        np.testing.assert_allclose(out, gold, atol=1e-6)
        classes = out.argmax(1)
        self.assertEqual([ZH[i] for i in classes], [r["predicted"] for r in pred])
        self.assertEqual(int((self.y == classes).sum()), 145)
        self.assertEqual(
            {pred[i]["id"] for i in np.flatnonzero(self.y != classes)},
            {"B32", "C20", "P05", "P07"},
        )

    def test_archived_results(self):
        summary = counts(RESULTS3, full=True, repeats=True)
        self.assertEqual(summary["gray"], [126, 149])
        self.assertEqual(summary["unseen"], [49, 152])
        mask = rows(RESULTS3 / "occlusion.csv")
        self.assertEqual(len(mask), 144)
        self.assertEqual(len({(r["id"], r["row"], r["column"]) for r in mask}), 144)


if __name__ == "__main__":
    unittest.main()
