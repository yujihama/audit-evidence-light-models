"""Train a Japanese line recognizer from random weights and our own print labels.

No external OCR inference, pseudo-labels, language model, OCR initialization or transferred head.
The optional teacher is the moving average of *this* training run on the corresponding clear print.
"""

import argparse
import copy
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import ink_grid
from .japanese import H, W, HERE
from .jp_press import open_press
from .sources import digest, dump, read_json

SEED = 70817291
CHARS, STRIDE, N = 3352, 4, ink_grid.LINES
# Separate clocks for data selection, geometric perturbations, model initialization and EMA updates.
NORMAL, HARD, SINGLE, EMPTY = 11, 33, 2, 2
BATCH = NORMAL + HARD + SINGLE + EMPTY
FRAMES = W // STRIDE
TAU = -6.5


def conv(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class Context(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.sequence = nn.Sequential(
            nn.Conv1d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Conv1d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm1d(c),
        )

    def forward(self, x):
        return F.silu(x + self.sequence(x))


class Encoder(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.visual = nn.Sequential(
            conv(1, 24, 2),
            conv(24, 32),
            conv(32, 64, 2),
            conv(64, 72),
            conv(72, 96, (2, 1)),
            conv(96, 128),
            conv(128, 160, (2, 1)),
            conv(160, 192),
            conv(192, channels, (2, 1)),
        )
        self.temporal = nn.Sequential(Context(channels), Context(channels))
        self.gate = nn.Sequential(nn.Conv1d(channels, 64, 1), nn.SiLU(), nn.Conv1d(64, 1, 1))

    def forward(self, image):
        x = self.temporal(self.visual(1.0 - image).squeeze(2))
        return x, self.gate(x.detach() if self.training else x)[:, 0]


class PrintNet(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.encoder = Encoder(channels)
        self.classifier = nn.Linear(channels, CHARS + 1)

    def forward(self, image):
        x, gate = self.encoder(image)
        y = x.transpose(1, 2)
        return self.classifier(y), gate, y


def anchors(pos):
    # Use coordinates of the printed ink. The label sequence remains independent of frame centres.
    n = len(pos)
    glyphs = pos["label"].astype(np.int64)
    lengths = pos["length"].astype(np.int64)
    boxes = pos["box"].astype(np.float32)
    x = (boxes[:, :, 0] + boxes[:, :, 2]) / 2
    if (lengths <= 0).any() or (lengths > 20).any() or (np.count_nonzero(glyphs, axis=1) != lengths).any():
        raise ValueError("Bad training lengths")
    if n == 0 or (glyphs > CHARS).any() or (glyphs < 0).any() or ((x <= 0) & (glyphs > 0)).any():
        raise ValueError("Invalid glyph annotation")
    return glyphs, lengths, x


def dense_targets(x, chars):
    # Scatter the blank padding into a throwaway slot. The CTC loss still contains every
    # letter when several tiny glyph centres would otherwise share one frame.
    grid = torch.zeros((len(x), FRAMES + 1), device=x.device, dtype=torch.long)
    cols = (x / STRIDE).long().clamp(0, FRAMES - 1)
    grid.scatter_reduce_(1, torch.where(chars > 0, cols, FRAMES), chars, "amax")
    return grid[:, :-1]


def verified(logits, target, lengths):
    """Only correct complete greedy transcripts can contribute feature distillation."""
    p, ids = logits.float().softmax(-1).max(-1)
    peaks = (ids > 0) & (ids != F.pad(ids[:, :-1], (1, 0)))
    seq = target.gather(1, (peaks.cumsum(1) - 1).clamp(0, target.shape[1] - 1))
    ok = (peaks.sum(1) == lengths) & (lengths > 0) & ((~peaks) | ((ids == seq) & (p >= 0.65))).all(1)
    return ok, peaks


def require_twins(valid, slots):
    if not slots:
        return valid
    if slots < 0 or slots % 2 or slots > len(valid):
        raise ValueError("Expected a whole number of mark pairs")
    mask = valid.clone()
    mask[:slots] = valid[:slots].reshape(-1, 2).all(1).repeat_interleave(2)
    return mask


def transfer(teacher, clean, labels, lengths, features, active, slots=0):
    with torch.no_grad():
        scores, _, embedding = teacher(clean)
        ok, peaks = verified(scores, labels, lengths)
        ok = require_twins(ok & active, slots)
        near = F.max_pool1d(peaks.float()[:, None], 3, stride=1, padding=1)[:, 0]
        weight = (0.08 + 0.92 * near) * ok[:, None]
    distance = 1.0 - F.cosine_similarity(features.float(), embedding.float(), dim=2)
    return (weight * distance).sum() / weight.sum().clamp_min(1), ok.sum()


def transform(images, x, params):
    """Apply the same subpixel scan to both members. The whole old raster stays in bounds."""
    (hh, ww) = images.shape[-2:]
    ax = 1 - params[:, 0:1] * 0.15
    bx = (1 - ax) * ww * params[:, 1:2] * 0.67
    ay = 1 - params[:, 2:3] * 0.14
    slope = (1 - ay) * hh * (params[:, 3:4] * 2 - 1) * 0.92
    xout = torch.arange(ww, device=images.device, dtype=torch.float32) + 0.5
    yout = torch.arange(hh, device=images.device, dtype=torch.float32) + 0.5
    u = (xout - bx) / (ww * ax)
    v = (yout[None, :, None] - 0.5 * hh - (u[:, None, :] - 0.5) * slope[:, None, :]) / (
        ay[:, None, :] * hh
    ) + 0.5
    grid = torch.stack((u[:, None, :].expand_as(v), v), dim=-1) * 2 - 1
    out = 1.0 - F.grid_sample(1.0 - images, grid, align_corners=False)
    return out, x * ax + bx


def enrolled(raw, style, treatment):
    """Pair all exposures by original. Discard either source if any matched view loses ink."""
    if not np.array_equal(raw["original"], style["original"]):
        raise ValueError("Source orders differ")
    good = np.flatnonzero(raw["ok"].all(1) & style["ok"].all(1))
    # One face per eligible original even in the mixed-font condition.
    mask = np.zeros(len(raw), dtype=bool)
    if treatment == "varied":
        mask[np.random.default_rng(SEED + 811).permutation(good)[: len(good) // 2]] = True
    elif treatment == "style":
        mask[good] = True
    elif treatment not in {"flat", "paper", "keep"}:
        raise ValueError("Unknown print treatment")
    return good, mask


class Prints:
    def __init__(self, folder, device):
        alphabet, geometry, geometry_pin = ink_grid.load(folder)
        arrays, rows = ink_grid.read_sources(folder)
        second, press_pin = open_press(folder, N)
        self.alphabet = alphabet
        self.geometry_pin = geometry_pin
        self.press_pin = press_pin
        self.device = device
        # Read the saved labels in Unicode order. The previous line reader's IDs are not used.
        labels, lens, centres = anchors(geometry)
        self.labels, self.lengths, self.centres = [
            torch.from_numpy(a).to(device) for a in (labels, lens, centres)
        ]
        self.single_count = len(arrays[-1])
        self.img = torch.empty((len(labels), 2, H, W), dtype=torch.uint8, device=device)
        self.negative = torch.empty((self.single_count, H, W), dtype=torch.uint8, device=device)
        self.other = torch.empty((N, H, W), dtype=torch.uint8, device=device)
        valid = np.zeros(N, bool)
        alternate = np.array(second["ok"], copy=True)
        off = 0
        for m, (a, truth) in enumerate(zip(arrays, rows, strict=True)):
            for start in range(0, len(a), 1024):
                stop = min(len(a), start + 1024)
                span = slice(off + start, off + stop)
                subset = a[start:stop]
                # The print receipt fixes the text. Compare it with the recovered classification labels.
                if any(
                    r["text"] != "".join(alphabet[v - 1] for v in ids[:k])
                    for r, ids, k in zip(truth[start:stop], labels[span], lens[span], strict=True)
                ):
                    raise ValueError("Label correspondence lost")
                real = subset["clean"]
                if off == N:
                    hard = subset["view"]
                    self.negative[start:stop].copy_(torch.from_numpy(subset["empty"].copy()))
                else:
                    ok = subset["ok"][:, 0]
                    valid[span] = ok
                    hard = np.where(ok[:, None, None], subset["paper"], real)
                    tilted = second["view"][span]
                    self.other[span].copy_(
                        torch.from_numpy(np.where(alternate[span, None, None], tilted, hard))
                    )
                self.img[span].copy_(torch.from_numpy(np.stack((real, hard), axis=1)))
            off += len(a)
            print("stored", m + 1, off, flush=True)
        if off != len(labels):
            raise ValueError("Incomplete image stack")
        self.valid = torch.tensor(valid, device=device)
        self.eligible = torch.tensor(alternate, device=device)
        self.totals = dict(
            primary=int(valid.sum()), secondary=int(alternate.sum()), normal=N, single=self.single_count
        )
        self.rng = torch.Generator(device=device).manual_seed(SEED + 13)
        self.consumed = torch.zeros(3, dtype=torch.long, device=device)

    def continuation(self, folder, treatment):
        from .reprint import load

        # Hold the chosen original IDs and their sequence fixed across every treatment.
        raw, pin = load(folder)
        style, self.style_pin = load(folder, additional=True)
        good, mask = enrolled(raw, style, treatment)
        self.rng.manual_seed(SEED + 323)
        if len(good) != 91970:
            raise ValueError("Unexpected reprint eligibility")
        arm = "flat" if treatment == "flat" else "paper"
        self.style_count = int(mask.sum())
        remap = np.full(N, -1, dtype=np.int32)
        remap[raw["original"][good]] = np.arange(len(good))
        if np.count_nonzero(remap >= 0) != len(good):
            raise ValueError("Repeated view")
        self.lookup = torch.tensor(remap, device=self.device)
        self.treatment = treatment
        self.alt_count = torch.zeros(2, dtype=torch.long, device=self.device)
        self.reprint_pin = pin
        self.available = len(good)
        if treatment == "keep":
            return

        def tensor(shape, dtype):
            return torch.empty((len(good), *shape), dtype=dtype, device=self.device)

        self.extra = tensor((2, H, W), torch.uint8)
        self.recentres = tensor((20,), torch.float32)
        for i in range(0, len(good), 1024):
            sl = slice(i, i + 1024)
            rows = good[sl]
            if treatment == "style":
                q = style[rows]
            else:
                q = raw[rows]
                if treatment == "varied":
                    q[mask[rows]] = style[rows[mask[rows]]]
            boxes = q["boxes"].astype(np.float32)
            loc = 0.5 * (boxes[:, :, 0] + boxes[:, :, 2])
            expected = self.labels[torch.tensor(q["original"].copy(), device=self.device)] > 0
            if not np.array_equal(expected.cpu().numpy(), loc > 0):
                raise ValueError("Mismatched new print coordinates")
            self.recentres[sl].copy_(torch.from_numpy(loc))
            self.extra[sl].copy_(torch.from_numpy(np.stack((q["clean"], q[arm]), axis=1)))

    def replace(self, pairs, primary, loc, active, p):
        """Return both clean and hard members, or neither, in the exact same coordinates."""
        idx = self.lookup[pairs].long()
        changed = (idx >= 0) & (p[: len(pairs), 7] < 0.86)
        changed[:HARD] &= active
        self.alt_count += torch.stack((changed[:HARD].sum(), changed[HARD:].sum()))
        if self.treatment == "keep":
            return
        safe = idx.clamp_min(0)
        incoming = self.extra[safe]
        incoming[HARD:, 1] = incoming[HARD:, 0]
        main = primary[: len(pairs)]
        main.copy_(torch.where(changed[:, None, None, None], incoming, main))
        xy = loc[: len(pairs)]
        xy.copy_(torch.where(changed[:, None], self.recentres[safe], xy))

    def punctuation(self, folder, slots):
        from .jp_marks import load, eligible

        raw, pin = load(folder)
        order = np.random.default_rng(SEED + 911).permutation(np.flatnonzero(eligible(raw)))
        if len(order) < 16000 or slots not in (6, 12):
            raise ValueError("Insufficient verified punctuation twins")
        data = raw[order]["twins"].reshape(-1)
        self.twin_slots = slots
        self.twin_count = len(data)
        self.twin_label, self.twin_len, self.twin_x = [
            torch.from_numpy(x).to(self.device) for x in anchors(data)
        ]
        self.twin_ink = torch.from_numpy(np.stack((data["clean"], data["view"]), axis=1)).to(self.device)
        self.twin_index = torch.arange(slots, device=self.device)
        return dict(input=pin, slots=slots, eligible=len(order))

    def use_twins(self, step, primary, texts, lens, loc, active, params):
        # Substitute hard slots only. Keep the original draw sequence for the matched control.
        n = self.twin_slots
        ix = (self.twin_index + (step - 48001) * n) % self.twin_count
        primary[:n] = self.twin_ink[ix]
        texts[:n] = self.twin_label[ix]
        lens[:n] = self.twin_len[ix]
        loc[:n] = self.twin_x[ix]
        active[:n] = True
        params[1:n:2] = params[:n:2].clone()

    def batch(self, step):
        count = NORMAL + HARD

        def choose(n, size):
            return torch.randint(n, (size,), generator=self.rng, device=self.device)

        pairs = choose(N, count)
        single = choose(self.single_count, SINGLE)
        ix = torch.cat([pairs, N + single])
        texts = self.labels[ix]
        lens = self.lengths[ix]
        p = torch.rand((BATCH, 8), generator=self.rng, device=self.device)
        primary = self.img[ix]
        clean = primary[:, 0]
        view = primary[:, 1]
        # Only substitute a second exposure if it survived the glyph support check.
        # During warm-up progressively introduce the hardest pairs.
        switch = (p[:HARD, 4] < 0.54) & self.eligible[pairs[:HARD]]
        view[:HARD] = torch.where(switch[:, None, None], self.other[pairs[:HARD]], view[:HARD])
        view[HARD:count] = clean[HARD:count]
        active = switch | self.valid[pairs[:HARD]]
        if step < 5000:
            active &= p[:HARD, 5] < step / 5000.0
            view[:HARD] = torch.where(active[:, None, None], view[:HARD], clean[:HARD])
        self.consumed += torch.stack(((active & ~switch).sum(), (active & switch).sum(), (~active).sum()))
        loc = self.centres[ix]
        if hasattr(self, "lookup"):
            self.replace(pairs, primary, loc, active, p)
        if hasattr(self, "twin_slots"):
            self.use_twins(step, primary, texts, lens, loc, active, p)
        blank = self.negative[single[:EMPTY]]
        data = torch.cat((primary, blank[:, None].expand(-1, 2, -1, -1)), dim=0).float() / 255.0
        # Half the batches keep the scan geometry as printed.
        if step % 2 == 0:
            data, loc = transform(data, torch.cat((loc, loc[:EMPTY])), p)
            loc = loc[:-EMPTY]
        return data[:, 1:2], data[:HARD, :1], texts, lens, dense_targets(loc, texts), active


def losses(net, batch, step, device, teacher=None, slots=0):
    im, ref, target, lens, anchors, active = batch
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits, gate, features = net(im)
        kd = logits.new_zeros(())
        matched = torch.zeros((), device=logits.device, dtype=torch.long)
        if teacher is not None and step >= 6000:
            kd, matched = transfer(teacher, ref, target[:HARD], lens[:HARD], features[:HARD], active, slots)
    k = len(target)
    lp = F.log_softmax(logits.float(), -1)
    # Supervised centres give rare glyphs a useful signal before CTC learns to emit.
    vals = -lp[:k].gather(-1, anchors[..., None]).squeeze(-1)
    dense = (vals * torch.where(anchors > 0, 1.0, 0.035)).sum() / (
        (anchors > 0).sum() + 0.035 * (anchors == 0).sum()
    )
    neg = -lp[k:, :, 0].mean()
    # The sparse readout can only mask likely blanks. It cannot produce a new class.
    activity = torch.zeros_like(gate, dtype=torch.float)
    activity[:k] = ((anchors > 0) | (logits[:k].argmax(-1) > 0)).float()
    gate_loss = F.binary_cross_entropy_with_logits(gate.float(), activity)
    ctc = lp.new_zeros(())
    weight = min(1.0, max(0.0, (step - 1200) / 2400))
    if weight:
        lengths = torch.full_like(lens, lp.shape[1])
        ctc = F.ctc_loss(lp[:k].transpose(0, 1), target, lengths, lens, zero_infinity=False)
    decay = 1 - min(1.0, step / 20000.0) * 0.92
    loss = weight * ctc + decay * dense + 0.45 * neg + gate_loss * 0.45 + kd * 0.7
    return loss, torch.stack((loss, ctc, dense, neg, kd, gate_loss, matched))


def export(net, out, alphabet):
    import onnxruntime as ort
    import distill_net

    out.mkdir(exist_ok=True, parents=True)
    net = net.cpu().eval()
    weights = net.classifier
    body = out / "line_body.onnx"
    distill_net.export_body(net.encoder, str(body), dict(head="line_head.npz", tau=TAU))
    np.savez(
        out / "line_head.npz", W=weights.weight.detach().numpy(), b=weights.bias.detach().numpy(), tau=TAU
    )
    (out / "chars.txt").write_bytes(alphabet.encode("utf-8"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(body), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(8148275)
    with torch.inference_mode():
        for width in (35, 136, 352, 632):
            src = rng.random((2, 1, H, width), dtype=np.float32)
            expected = net.encoder(torch.from_numpy(src))
            predicted = sess.run(None, {"image": src})
            for a, b in zip(predicted, expected, strict=True):
                np.testing.assert_allclose(a, b.numpy(), rtol=2e-4, atol=2e-4)
    return {p: digest(out / p) for p in ("line_body.onnx", "line_head.npz", "chars.txt")}


def train(args):
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    source = Prints(args.folder, device)
    print(source.totals, device, len(source.alphabet), flush=True)
    net = PrintNet().to(device).train()
    extension = {}
    if args.refine:
        # The only continuation allowed is our own clean-print EMA from this experiment.
        from .print_release import check_run

        base = args.folder / "print_kd"
        run = check_run(base)
        if (
            not args.kd
            or run["teacher"] != "self_ema"
            or run["initial"] != "random"
            or run.get("continuation")
        ):
            raise ValueError("Expected a fresh self-distilled print base")
        weights = torch.load(base / "ema.pt", map_location="cpu", weights_only=True)
        if weights["step"] != run["steps"]:
            raise ValueError("Incomplete clean print checkpoint")
        net.load_state_dict(weights["ema"], strict=True)
        slots = {"marks6": 6, "marks12": 12}.get(args.refine, 0)
        source.continuation(args.folder, "style" if slots else args.refine)
        if slots:
            ext = source.punctuation(args.folder, slots)
            extension["punctuation"] = dict(
                **ext, draws=slots * args.steps, distinct=min(source.twin_count, slots * args.steps)
            )
        extension["continuation"] = dict(
            checkpoint=run["checkpoint"],
            recipe=digest(base / "training.json"),
            base_steps=run["steps"],
            arm=args.refine,
            additional=source.reprint_pin,
            styles=source.style_pin,
            changed=source.style_count,
            eligible=source.available,
        )
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optim = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.007)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=args.lr, total_steps=args.steps, pct_start=0.075
    )
    stats = torch.zeros(7, device=device)
    logs = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        progress = step + (48000 if args.refine else 0)
        batch = source.batch(progress)
        optim.zero_grad(set_to_none=True)
        loss, measure = losses(
            net, batch, progress, device, ema if args.kd else None, getattr(source, "twin_slots", 0)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        optim.step()
        sched.step()
        with torch.no_grad():
            alpha = max(0.009, 5.0 / (step + 5.0))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), alpha)
            for a, b in zip(ema.buffers(), net.buffers(), strict=True):
                if a.is_floating_point():
                    a.lerp_(b, alpha)
            stats += measure
        if step == 1 or step % 500 == 0 or step == args.steps:
            ll, cc, dd, nnn, ss, gg, align = stats.tolist()
            if not math.isfinite(ll):
                raise ValueError("Nonfinite scratch training loss")
            elapsed = time.monotonic() - started
            logs.append(
                dict(
                    step=step,
                    loss=ll / step,
                    ctc=cc / step,
                    dense=dd / step,
                    negative=nnn / step,
                    match=int(align),
                    features=ss / step,
                    gate=gg / step,
                )
            )
            print(
                step,
                round(elapsed, 1),
                *(round(v, 5) for v in (ll / step, cc / step, dd / step, nnn / step, ss / step, gg / step)),
                int(align),
                flush=True,
            )
        if step % 4000 == 0 or step == args.steps:
            torch.save(dict(ema=ema.state_dict(), step=step, logs=logs), out / "ema.tmp")
            (out / "ema.tmp").replace(out / "ema.pt")
    if args.refine:
        extension["continuation"]["paired_slots"] = source.alt_count.tolist()
    models = export(ema, out, source.alphabet)
    dump(
        out / "training.json",
        dict(
            models=models,
            **extension,
            seed=SEED,
            initial="random",
            characters=len(source.alphabet),
            fonts=ink_grid.FONTS_SHA,
            geometry=source.geometry_pin,
            press=source.press_pin,
            input=source.totals,
            draws=dict(zip(("primary", "secondary", "clear"), source.consumed.tolist(), strict=True)),
            paper=read_json(HERE / "paper.lock.json")["sha256"],
            teacher="self_ema" if args.kd else None,
            batch=BATCH,
            hard=HARD,
            clean=NORMAL,
            singles=SINGLE,
            blank=EMPTY,
            steps=args.steps,
            lr=args.lr,
            stats=logs,
            params=sum(p.numel() for p in net.parameters()),
            checkpoint=digest(out / "ema.pt"),
            device=device,
            torch=str(torch.__version__),
            opencv=cv2.__version__,
            numpy=np.__version__,
        ),
    )
    print("export", models, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kd", action="store_true")
    p.add_argument(
        "--refine",
        choices=("keep", "flat", "paper", "style", "varied", "marks6", "marks12"),
        help="Matched continuations of our own scratch model",
    )
    p.add_argument("--steps", type=int, default=48000)
    p.add_argument("--lr", type=float, default=0.00145)
    a = p.parse_args()
    if a.steps < 8000 or a.lr <= 0:
        p.error("positive learning rate and full curriculum required")
    train(a)
