"""CPU patch classification and review-only suggestions. No lexicon or expected value is available."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from field_audit.provenance import digest
from .optics import H, W, LABELS, SCALES, targets, disagreement


class Reader:
    def __init__(self, path, expected, threads=4):
        path = Path(path)
        if not 1 <= threads <= 64 or digest(path) != expected:
            raise ValueError("Missing or changed visual checker")
        self.sha256 = expected
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = threads
        cfg.inter_op_num_threads = 1
        cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("This checker requires CPU execution")

    def predict(self, patches):
        for ix in range(0, len(patches), 192):
            x = np.asarray(patches[ix : ix + 192], dtype=np.float32)[:, None] / 255.0
            if x.shape[1:] != (1, H, W):
                raise ValueError("Wrong patch shape")
            (logits,) = self.session.run(None, {"ink": x})
            if logits.shape != (len(x), len(LABELS) + 1) or not np.all(np.isfinite(logits)):
                raise ValueError("Bad patch predictions")
            v = np.exp(logits - logits.max(1, keepdims=True))
            yield from v / v.sum(axis=1, keepdims=True)

    def inspect(self, requests):
        if not requests:
            return {}
        values = list(self.predict([p for *_, views in requests for p in views]))
        probs = np.asarray(values).reshape(len(requests), len(SCALES), len(LABELS) + 1)
        out = {}
        for (idx, j, g, x, _), p in zip(requests, probs, strict=True):
            best = int(p.mean(0).argmax())
            top = (LABELS + "?")[best]
            item = dict(
                index=j,
                group=g,
                center=round(x, 4),
                top=top,
                unanimous=bool(np.all(p.argmax(axis=1) == best)),
                floor=round(float(p[:, best].min()), 6),
                votes=[(LABELS + "?")[int(k)] for k in p.argmax(axis=1)],
            )
            out.setdefault(idx, []).append(item)
        return out

    def review(self, image, fields, cutoffs):
        slots = self.inspect(list(targets(image, fields)))
        for idx, evidence in slots.items():
            f = fields[idx]
            if f.get("auto_value") is not None or f.get("coverage_verified") or f["status"] != "要確認":
                raise ValueError("The checker can only handle review fields")
            previous = f["candidate"]
            proposed = disagreement(previous, evidence, cutoffs)
            f["lens"] = {"previous": previous, "proposed": proposed, "checks": evidence, "model": self.sha256}
            if proposed != previous:
                # Keep the two full-field readings and ranking unchanged. Display both versions for review.
                f.update(candidate=proposed, display=proposed + "  （初回 " + previous + "）")
                f["reasons"].append("lens_dispute")
        return fields
