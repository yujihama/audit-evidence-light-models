"""Regressions for isolated glyph checks, complete review records and paired evaluation."""

import copy
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from field_audit.vision import prepare
from field_lens import optics
from field_lens.__main__ import execute
from field_lens.reader import Reader
from field_lens.study import score, winner

try:
    from field_lens import data, evaluate
except ImportError:
    data = evaluate = None

try:
    import torch
    from field_lens.train import reliable, transfer
except ImportError:
    torch = None


def sample():
    image = np.full((38, 124), 255, np.uint8)
    image[8:31, 20:29] = 0
    image[8:31, 49:61] = 0
    meta = prepare(image, 0)[0]
    reads = [dict(text="0I", peaks=[{}, {}], reader=k, centers=[[24, 20], [56, 20]]) for k in (0, 1)]
    row = dict(
        id="a",
        kind="id",
        candidate="0I",
        display="0I",
        status="要確認",
        auto_value=None,
        reasons=[],
        coverage_verified=False,
        image=meta,
        rotation=0,
        box=[0, 0, 124, 38],
        readings=reads,
    )
    return image, row


POLICY = {k: 0.90 for k in optics.PAIRS}


class Review(unittest.TestCase):
    def test_two_reader_coverage_required(self):
        image, f = sample()
        jobs = list(optics.targets(image, [f]))
        self.assertEqual([j[1] for j in jobs], [0, 1])
        self.assertEqual(np.stack(jobs[0][-1]).shape, (3, 40, 96))
        f["readings"][1]["centers"][0][0] += 16
        self.assertEqual(len(list(optics.targets(image, [f]))), 1)
        f["readings"][1]["text"] = "□I"
        self.assertFalse(list(optics.targets(image, [f])))
        f["readings"].pop()
        self.assertFalse(list(optics.targets(image, [f])))

    def test_suppress_fragile_reads(self):
        image, f = sample()
        for item in (
            dict(status="未検出"),
            dict(candidate="□0"),
            dict(status="確定"),
            dict(auto_value="0I"),
            dict(kind="account"),
            dict(kind="jp_line"),
            dict(error="missing"),
        ):
            self.assertFalse(list(optics.targets(image, [dict(f, **item)])))
        with self.assertRaises(ValueError):
            list(optics.targets(255 - image, [f]))

    def test_per_character_veto_and_maximum_one(self):
        a = dict(index=0, group="0O", top="O", floor=0.91, unanimous=True)
        b = dict(index=1, group="1I", top="1", floor=0.999, unanimous=True)

        def read(items, p=POLICY):
            return optics.disagreement("0I", items, p)

        self.assertEqual(read([a]), "OI")
        for slots in ([a, b], [dict(a, unanimous=False)], [dict(b, floor=0.89)], [dict(a, top="?")], []):
            self.assertEqual(read(slots), "0I")
        self.assertEqual(read([dict(b, floor=1)], {g: 1.0 for g in POLICY}), "0I")
        with self.assertRaises(ValueError):
            read([dict(a, index=1)])
        with self.assertRaises(ValueError):
            read([a], {})

    def test_original_proposal_retained(self):
        image, b = sample()
        reader = Reader.__new__(Reader)
        reader.sha256 = "test"
        row = dict(index=1, group="1I", top="1", unanimous=True, floor=0.99)
        with patch.object(reader, "inspect", return_value={0: [row]}):
            out = reader.review(image, [b], POLICY)[0]
        self.assertEqual(out["lens"]["previous"], "0I")
        self.assertEqual(out["candidate"], "01")
        self.assertIn("0I", out["display"])
        self.assertIsNone(out["auto_value"])
        self.assertFalse(out["coverage_verified"])
        self.assertEqual(out["status"], "要確認")

    def test_unavailable_model_preserves_inventory(self):
        spec = dict(
            number=1, width=200, height=90, fields=[dict(id="a", kind="amount", box=[10, 0, 100, 50])]
        )
        manifest = {"documents": [dict(id="source", file="missing.png", pages=[spec])]}
        with patch("field_lens.__main__.Regions", side_effect=ValueError("wrong checker")):
            report = execute(manifest, Path("."), 1, 216)
        self.assertEqual(report["expected_fields"], 1)
        self.assertEqual(report["statuses"], {"処理失敗": 1})

    def test_count_regressions_and_no_candidate(self):
        alt = dict(index=0, group="0O", top="O", unanimous=True, floor=0.997)
        statistics = score(
            [("dev", i, "id", "0I", t, [alt]) for i, t in enumerate(("0I", "OI", "OO"))], POLICY
        )
        self.assertEqual(
            [statistics[k] for k in ("n", "changed", "harm", "fixes", "changed_error")], [3, 3, 1, 1, 1]
        )
        self.assertIsNone(winner({"a": dict(eligible=False, utility=100)}))


@unittest.skipUnless(data is not None, "Optional evaluation dependencies")
class Pairs(unittest.TestCase):
    def test_loss_of_evidence(self):
        a = np.full((20, 22), 255, np.uint8)
        b = a.copy()
        b[11:15, 11:15] = 0
        c = a.copy()
        c[12:18, 11:14] = 0
        self.assertTrue(data.visible((b, c, a)))
        self.assertFalse(data.visible((b, b, a)))
        self.assertFalse(data.visible((b, a, a)))

    def test_bootstrap_clusters_and_release_conditions(self):
        entries = {
            i: dict(n=208, base=195, proposed=197, pairs=32, base_both=24, proposed_both=25)
            for i in range(evaluate.COUNT)
        }
        m = evaluate.bootstrap(entries)
        self.assertEqual(m["fields"]["delta"], 256)
        self.assertEqual(m["pairs"]["delta"], 128)
        self.assertGreater(m["fields"]["ci95"][0], 0.0)
        groups = {
            k: dict(proposed=100, base=100, base_both=12, proposed_both=12, changed=0)
            for k in ("regular", "blank", "amount", "id", "held", "matched")
        }
        probe = dict(by=groups, bootstrap=m)
        self.assertTrue(all(evaluate.gate(probe).values()))
        for g in groups:
            t = copy.deepcopy(probe)
            t["by"][g]["base"] += 1
            self.assertFalse(all(evaluate.gate(t).values()))
        groups["matched"]["proposed_both"] -= 1
        self.assertFalse(all(evaluate.gate(probe).values()))
        entries.pop(2)
        with self.assertRaises(ValueError):
            evaluate.bootstrap(entries)


@unittest.skipUnless(torch is not None, "Optional learning packages")
class Transfer(unittest.TestCase):
    def test_both_siblings_must_match(self):
        lgt = torch.zeros(8, 9)
        lgt[range(8), [0, 1, 0, 0, 0, 1, 8, 8]] = 10
        lgt[4, 0] = 0.5
        y = torch.tensor([[0, 1], [0, 1], [0, 1], [8, 8]])
        keep = reliable(lgt, y)
        self.assertEqual(keep.tolist(), [True, False, False, False])
        feats = torch.eye(8, requires_grad=True)
        result = transfer((lgt.clone().requires_grad_(), feats), (lgt + 1, torch.ones(8, 8)), keep)
        result.backward()
        self.assertTrue(feats.grad[:2].abs().sum() > 0)
        self.assertTrue(feats.grad[2:].abs().sum() == 0)
        self.assertEqual(float(transfer((lgt, feats.detach()), (lgt, feats.detach()), keep & False)), 0.0)


if __name__ == "__main__":
    unittest.main()
