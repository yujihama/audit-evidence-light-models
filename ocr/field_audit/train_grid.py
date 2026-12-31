"""Clean, independent training for audit tables. Reuse network code only, never t2 weights."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from train_table import Sig, TableNet, loss_fn

from .image import MODEL
from .synth import draw_text, fonts, make_text

SEED, CHECK = 928117, 812542


def strips(paths, rng):
    return [draw_text(make_text(rng), rng.choice(paths), size=32)[0] for _ in range(1800)]


def document(rng, noise, pool, h=576, w=800):
    """Render variable-size rows, spanning cells, blank cells and non-table distractors."""
    page = np.full((h, w), rng.randint(225, 255), np.uint8)
    truth = np.zeros((3, h // 2, w // 2), np.uint8)
    m = rng.randint(11, 69)
    y = rng.randint(12, 60)
    tone = rng.randint(0, 70)
    thick = rng.choice([1, 1, 1, 2])

    def put(x_start, t, r, b, size, align=0):
        tile = rng.choice(pool)
        height = min(size, b - t - 3)
        width = min(r - x_start - 5, round(tile.shape[1] / tile.shape[0] * height * rng.uniform(0.83, 1.23)))
        if min(height, width) < 3:
            return
        strip = cv2.resize(tile, (width, height), interpolation=cv2.INTER_LINEAR)
        gap = min(rng.randint(3, 12), r - x_start - width - 1)
        x = (x_start + gap, r - width - gap, (x_start + r - width) // 2)[align]
        yy = t + (b - t - height) // 2 + rng.randint(-1, 1)
        roi = page[yy : yy + height, x : x + width]
        np.minimum(roi, cv2.subtract(255 - strip, 0) if not tone else cv2.add(255 - strip, tone), out=roi)

    def prose(top, n, fs):
        for _ in range(n):
            if top + fs * 2 >= h:
                break
            x = m
            stop = rng.randint(w // 3, w - m)
            while x < stop:
                r = min(stop, x + rng.randint(55, 180))
                put(x, top, r, top + fs * 2, fs)
                x = r
            if rng.random() < 0.18:
                cv2.line(page, (m, top + fs * 2), (stop, top + fs * 2), tone, 1)
            top += fs * 2
        return top

    if rng.random() < 0.1:
        if rng.random() < 0.7:
            cv2.rectangle(page, (m, y), (w - m, h - y), tone, thick)
        prose(y + 2, rng.randint(1, 20), rng.randint(9, 22))
    else:
        if rng.random() < 0.47:
            y = prose(y, rng.randint(1, 3), rng.randint(10, 19)) + rng.randint(6, 28)
        while y < h - 90:
            size = rng.randint(8, 23)
            pitch = round(size * rng.uniform(1.55, 3.0))
            x0 = m + rng.randint(0, w // 8)
            x1 = w - m - rng.randint(0, w // 6)
            cnt = rng.randint(2, min(9, max(3, (x1 - x0) // (size * 4))))
            weights = noise.uniform(0.72, 1.55, cnt).cumsum()
            xs = [x0] + [x0 + round(v / weights[-1] * (x1 - x0)) for v in weights]
            ys = [y]
            limit = rng.randint(3, 12) if rng.random() < 0.4 else 40
            for _ in range(limit):
                nxt = ys[-1] + pitch + rng.randint(-2, 3)
                if rng.random() < 0.08:
                    nxt += rng.randint(8, 30)
                if nxt > h - 8:
                    break
                ys.append(nxt)
            if len(ys) < 3:
                break
            style = rng.choice(["all", "all", "row", "row", "plain", "plain", "band", "frame"])
            line = rng.randint(10, 185)
            if style == "frame":
                cv2.rectangle(page, (x0, y), (x1, ys[-1]), line, thick)
            cv2.rectangle(
                truth[0],
                (round(x0 / 2) + 1, round(y / 2) + 1),
                (round(x1 / 2) - 1, round(ys[-1] / 2) - 1),
                1,
                -1,
            )
            aligns = rng.choices([0, 1, 2], weights=[5, 4, 1], k=cnt)
            blocks = []
            for i, (t, b) in enumerate(zip(ys, ys[1:])):
                if style == "band" and i % 2 == 0:
                    page[t:b, x0:x1] = rng.randint(188, 229)
                j = 0
                while j < cnt:
                    end = j + (2 if j + 1 < cnt and rng.random() < (0.21 if i == 0 else 0.027) else 1)
                    x_start, r = xs[j], xs[end]
                    if rng.random() > 0.07:
                        put(x_start, t, r, b, size + rng.randint(-1, 1), aligns[j])
                    blocks.append((x_start, t, r, b))
                    j = end
            for x_start, t, r, b in blocks:
                if style == "all":
                    cv2.rectangle(page, (x_start, t), (r, b), line, thick)
                for a in (t, b):
                    if style == "row":
                        cv2.line(page, (x_start, a), (r, a), line, thick)
                    cv2.line(truth[1], (round(x_start / 2), round(a / 2)), (round(r / 2), round(a / 2)), 1)
                for a in (x_start, r):
                    cv2.line(truth[2], (round(a / 2), round(t / 2)), (round(a / 2), round(b / 2)), 1)
            y = ys[-1] + rng.randint(16, 47)
            if rng.random() < 0.35:
                y = prose(y, rng.randint(1, 4), rng.randint(9, 18)) + rng.randint(6, 20)
            if rng.random() < 0.42:
                break
    if rng.random() < 0.42:
        small = cv2.resize(
            page,
            (round(w * rng.uniform(0.72, 1.0)), round(h * rng.uniform(0.4, 0.91))),
            interpolation=cv2.INTER_AREA,
        )
        small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.24, 0.59))
        if rng.random() < 0.72:
            small = cv2.threshold(small, rng.randint(122, 190), 255, cv2.THRESH_BINARY)[1]
        page = cv2.resize(small, (w, h), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_NEAREST]))
    if rng.random() < 0.33:
        mtx = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2.0, 2.0), 1)
        page = cv2.warpAffine(page, mtx, (w, h), borderValue=255)
        mtx[:, 2] /= 2
        truth = np.stack(
            [cv2.warpAffine(mask, mtx, (w // 2, h // 2), flags=cv2.INTER_NEAREST) for mask in truth]
        )
    return page, truth


class Pages(torch.utils.data.IterableDataset):
    def __init__(self, paths, seed):
        self.paths, self.seed = paths, seed

    def __iter__(self):
        cv2.setNumThreads(1)
        worker = torch.utils.data.get_worker_info()
        seed = self.seed + (worker.id if worker else 0)
        rng = random.Random(seed)
        noise = np.random.default_rng(seed)
        pool = strips(self.paths, rng)
        while True:
            x, y = document(rng, noise, pool)
            yield torch.from_numpy(x[None]), torch.from_numpy(y)


@torch.no_grad()
def evaluate(net, samples, device):
    net.eval()
    x, y = samples
    pred = torch.cat([net(batch.to(device).float() / 255.0).cpu() for batch in x.split(4)]) > 0.0
    gt = y > 0
    metrics = dict(iou=float((pred[:, 0] & gt[:, 0]).sum() / (pred[:, 0] | gt[:, 0]).sum()))
    for c, key in [(1, "rows"), (2, "cols")]:

        def near(arr):
            return F.max_pool2d(arr[:, c : c + 1].float(), 3, 1, 1)[:, 0] > 0

        metrics[key] = dict(
            precision=float((pred[:, c] & near(gt)).sum() / pred[:, c].sum().clamp_min(1)),
            recall=float((gt[:, c] & near(pred)).sum() / gt[:, c].sum().clamp_min(1)),
        )
    net.train()
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    paths = fonts()
    val = next(iter(torch.utils.data.DataLoader(Pages(paths, CHECK), batch_size=48)))
    loader = iter(
        torch.utils.data.DataLoader(
            Pages(paths, SEED),
            batch_size=args.batch,
            num_workers=args.workers,
            pin_memory=args.device == "cuda",
        )
    )
    model = TableNet().to(args.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=args.steps, pct_start=0.065)
    start = time.monotonic()
    metrics = []
    for step in range(1, args.steps + 1):
        x, y = next(loader)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
            logits = model(x.to(args.device).float() / 255.0)
        loss = loss_fn(logits.float(), y.to(args.device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        schedule.step()
        if step == 1 or step % 250 == 0:
            print(f"{step} {time.monotonic() - start:.1f}s loss {loss.item():.4f}", flush=True)
        if step % 1000 == 0 or step == args.steps:
            metrics.append(dict(step=step, **evaluate(model, val, args.device)))
            torch.save(model.state_dict(), out / "grid.pt")
            print(metrics[-1], flush=True)
    net = Sig(model.cpu()).eval()
    image = val[0][:1].float() / 255.0
    path = out / "grid.onnx"
    torch.onnx.export(
        net,
        (image,),
        str(path),
        input_names=["image"],
        output_names=["prob"],
        dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "prob": {0: "n", 2: "h2", 3: "w2"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": image.numpy()})[0]
    error = float(np.max(abs(net(image).detach().numpy() - actual)))
    if error > 0.0005:
        raise ValueError(f"Export mismatch {error}")
    meta = dict(
        seed=SEED,
        validation_seed=CHECK,
        workers=args.workers,
        batch=args.batch,
        samples=args.batch * args.steps,
        validation=metrics,
        onnx_max_error=error,
        fonts_sha256=hashlib.sha256((MODEL / "fonts.json").read_bytes()).hexdigest(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (out / "grid.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
