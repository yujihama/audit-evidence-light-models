"""Train an optional Japanese crop reader from the local commercial H1. No page-OCR setting is changed."""

import argparse
import copy
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import distill_net

from .degrade import MODES, simulate
from .japanese import H, HERE, PARENT, PINS, SIZES, TRAIN_TYPE, W, parent
from .paper import load_bank
from .sources import FONTS_SHA, checked, digest, dump, read_json

PIN = "ec99bb9ad7f3680503d05b7a534c7dc8bb604d943224e9e7f5bf1e28e739c274"
SEED = 4599126


def inputs(folder, arm, extra=False, *, context=False):
    alphabet = parent()
    if context:
        from .jp_context import SAMPLES as N

        pin = read_json(HERE / "context.lock.json")["sha256"]
    elif extra:
        from .jp_extra import N

        pin = read_json(HERE / "extra.lock.json")["sha256"]
    else:
        N, pin = SIZES["train"], PIN
    meta = read_json(checked(folder / "input.json", pin))
    if (
        meta["parent"] != PINS
        or meta["fonts_sha256"] != FONTS_SHA
        or meta["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
        or meta["unique"] != N
        or arm not in ("paper", "uniform", "mixed")
    ):
        raise ValueError("Wrong Japanese teacher or data")
    samples = np.load(checked(folder / "lines.npy", meta["sha256"]), allow_pickle=False, mmap_mode="r")
    data = read_json(checked(folder / "originals.json", meta["labels"]))
    if len(data) != N or samples.dtype != TRAIN_TYPE or samples.shape != (len(data),):
        raise ValueError("Partial Japanese corpus")
    targets = np.zeros((len(data), 20), np.int64)
    lengths = np.zeros(len(data), np.int64)
    ids = {c: i + 1 for i, c in enumerate(alphabet)}
    for i, row in enumerate(data):
        text = row["text"]
        lengths[i] = len(text)
        targets[i, : len(text)] = [ids[c] for c in text]
    # Match the two experiments even when different variants obscure different letters.
    valid = np.flatnonzero(samples["ok"].all(axis=1))
    return samples, valid, targets, lengths


def scan_inputs(root):
    from .jp_scans import DTYPE, SEED as SCAN_SEED

    lock = read_json(HERE / "scans.lock.json")
    views = {}
    for name in ("scans", "flat"):
        folder = root / name
        meta = read_json(checked(folder / "input.json", lock[name]))
        paper = read_json(HERE / "paper.lock.json")["sha256"] if name == "scans" else None
        if meta["source"] != PIN or meta["paper"] != paper or meta["seed"] != SCAN_SEED:
            raise ValueError("Wrong fax source")
        a = np.load(checked(folder / "scans.npy", meta["sha256"]), allow_pickle=False, mmap_mode="r")
        if a.dtype != DTYPE or a.shape != (SIZES["train"],):
            raise ValueError("Unexpected fax records")
        views[name] = a
    return views, lock


def select_views(samples, valid, arm, extra, additional=None, context=None):
    # Pair the treatment and control by original ID, augmentation and random seed.
    # The two branches have exactly the same set of legible views in the same order.
    # Store view indices only. Multiple training runs share read-only mapped images.
    images = [samples["paper"], samples["uniform"]]
    sources = [samples["clean"]]
    selector = np.full(len(valid), int(arm == "uniform"), np.uint8)
    if arm == "mixed":
        # On near-binary faxes, use neutral paper. Keep the learnt paper patterns
        # where local illumination varies across a camera shot or an older copy.
        selector = np.isin(valid % len(MODES), [MODES.index(k) for k in ("fax", "copy", "fax_jpeg")]).astype(
            np.uint8
        )
    indices = [valid]
    blocks = [selector]
    if extra is not None:
        ok = extra["scans"]["ok"] & extra["flat"]["ok"]
        for j in range(2):
            ix = np.flatnonzero(ok[:, j])
            use_flat = arm == "uniform" or (arm == "mixed" and j == 0)
            block = extra["flat" if use_flat else "scans"]
            indices.append(ix)
            blocks.append(np.full(len(ix), len(images), np.uint8))
            images.append(block["copies"][:, j])
    total = len(samples)
    for extension in (additional, context):
        if extension is None:
            continue
        from .jp_extra import STYLES, NEUTRAL

        data, ix = extension
        group = np.full(len(ix), int(arm == "uniform"), np.uint8)
        if arm == "mixed":
            group = np.asarray([s in NEUTRAL for s in STYLES], np.uint8)[ix % len(STYLES)]
        blocks.append(group + len(images))
        images.extend([data["paper"], data["uniform"]])
        sources.append(data["clean"])
        indices.append(ix + total)
        total += len(data)
    slots = np.concatenate(blocks)
    originals = np.concatenate(indices)
    ends = np.cumsum([len(arr) for arr in sources])
    starts = np.r_[0, ends[:-1]]
    rows = originals - starts[np.searchsorted(ends, originals, side="right")]

    def fetch(ix, index):
        active = np.searchsorted(ends, index, side="right")
        clean = np.stack([sources[b][i - starts[b]] for i, b in zip(index, active, strict=True)])
        hard = np.stack([images[slots[i]][rows[i]] for i in ix])
        return clean, hard

    return fetch, originals


def negatives(arm):
    paper = (
        load_bank(HERE / "material_bank", read_json(HERE / "paper.lock.json")["sha256"])
        if arm != "uniform"
        else None
    )
    rng = np.random.default_rng(SEED)
    lines = []
    for i in range(768):
        sheet = np.full((H, W), 255, np.uint8)
        if i % 2:
            y = int(rng.choice([0, 1, H - 2, H - 1]))
            sheet[y, :] = rng.integers(0, 160)
        if i % 5 == 2:
            sheet[:, int(rng.choice([0, 1, W - 2, W - 1]))] = rng.integers(0, 100)
        material = paper[i % len(paper)] if paper is not None else None
        mode = MODES[(i // 5) % len(MODES)]
        if arm == "mixed" and mode in ("fax", "copy", "fax_jpeg"):
            material = None
        line, _ = simulate(sheet, mode, SEED + i, material)
        lines.append(line)
    return np.stack(lines)


def verified(logits, activity, tau, target, lengths):
    """Transfer from a clean line only when greedy CTC including punctuation matches the entire label."""
    ids = logits.argmax(-1)
    ids = torch.where(activity > tau, ids, 0)
    peaks = (ids > 0) & (ids != F.pad(ids[:, :-1], (1, 0)))
    rank = (peaks.long().cumsum(1) - 1).clamp(0, target.shape[1] - 1)
    match = (peaks.sum(1) == lengths) & ((~peaks) | (target.gather(1, rank) == ids)).all(1)
    return match, peaks


def supervision(scores, labels, lengths, blank_rows):
    count = len(labels)
    lp = scores[:count].float().log_softmax(-1).transpose(0, 1)
    ctc = F.ctc_loss(lp, labels, torch.full_like(lengths, lp.shape[0]), lengths, zero_infinity=True)
    blank = -scores[-blank_rows:].float().log_softmax(-1)[:, :, 0].mean()
    return ctc, blank


def consistency(ref, read, peaks, valid):
    """Anchor the embedding near known character positions. The emission gate sees the same reference."""
    features, gate = read
    truth, target = ref
    focus = F.max_pool1d(peaks.float()[:, None], 5, stride=1, padding=2)[:, 0]
    weights = (0.18 + focus) * valid[:, None]
    feature = F.smooth_l1_loss(features.float(), truth.float(), beta=0.15, reduction="none").mean(1)
    activity = F.smooth_l1_loss(gate.float(), target.float(), reduction="none")
    return ((feature + 0.006 * activity) * weights).sum() / weights.sum().clamp_min(1)


def train(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(SEED)
    samples, valid, targets, lengths = inputs(args.data, args.arm)
    extra, lock = scan_inputs(args.data.parent) if args.scans else (None, None)
    additional = None
    extra_pin = None
    if args.extra:
        extra_pin = read_json(HERE / "extra.lock.json")["sha256"]
        fresh, ix, labels, lens = inputs(args.data.parent / "extra", args.arm, extra=True)
        targets, lengths = np.concatenate((targets, labels)), np.concatenate((lengths, lens))
        additional = fresh, ix
    context_data = context_pin = None
    if args.context:
        context_pin = read_json(HERE / "context.lock.json")["sha256"]
        new, ix, labels, lens = inputs(args.data.parent / "context", args.arm, context=True)
        targets, lengths = np.concatenate((targets, labels)), np.concatenate((lengths, lens))
        context_data = new, ix
    fetch, originals = select_views(samples, valid, args.arm, extra, additional, context_data)
    del extra
    press = None
    if args.press:
        from .jp_press import open_press

        alternate, pin = open_press(args.data.parent, len(targets))
        exposures = np.random.default_rng(SEED + 1287)
        press = dict(input=pin, draws=0, seed=SEED + 1287)
        seen = np.zeros(len(targets), bool)
    singles = None
    if args.singles:
        from .jp_singles import load

        glyphs, glyph_pin = load(args.data.parent)
        rng_glyphs = np.random.default_rng(SEED + 2861)
        schedule_glyphs = np.concatenate(
            [rng_glyphs.permutation(len(glyphs)) for _ in range(1 + args.steps // len(glyphs))]
        )[: args.steps]
        singles = dict(
            input=glyph_pin, draws=args.steps, distinct=int(len(np.unique(schedule_glyphs))), seed=SEED + 2861
        )
    blanks = negatives(args.arm)
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    teacher = distill_net.Teacher(str(PARENT / "line_body.onnx")).to(device).eval().requires_grad_(False)
    tau = float(np.load(PARENT / "line_head.npz", allow_pickle=False)["tau"])
    net = copy.deepcopy(teacher.body).train()
    for p in net.parameters():
        if p.is_floating_point():
            p.requires_grad_(True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    weights = [p for p in net.parameters() if p.requires_grad]
    avg = [b for a, b in zip(net.parameters(), ema.parameters(), strict=True) if a.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps, pct_start=0.08)
    # Keep independent streams for clean prints, negatives and degraded lines.
    hard, clean, blank = 24, 8, 2
    n = hard + clean
    ids = np.concatenate(
        [rng.permutation(len(originals)) for _ in range(1 + args.steps * hard // len(originals))]
    )
    ids = ids[: args.steps * hard].reshape(args.steps, hard)
    good = np.zeros(5, dtype=np.float64)
    history = []
    t = time.monotonic()
    print(
        "Data",
        len(originals),
        args.arm,
        "device",
        device,
        "distillation",
        args.kd,
        "steps",
        args.steps,
        flush=True,
    )

    def to(x):
        return torch.from_numpy(x).to(device)

    for step, ix in enumerate(ids, 1):
        index = np.concatenate((originals[ix], rng.integers(len(lengths), size=clean)))
        sampled_labels = targets[index]
        sampled_lengths = lengths[index]
        source, damaged = fetch(ix, index)
        if press is not None:
            # Keep the same source IDs, labels, teacher and negative samples as the longer control.
            use = alternate["ok"][index[:hard]] & (exposures.random(hard) < 0.5)
            ids_used = index[:hard][use]
            damaged[use] = alternate["view"][ids_used]
            seen[ids_used] = True
            press["draws"] += len(ids_used)
        if args.reference_control:
            # Hold the line IDs, negative examples and random streams fixed.
            damaged = source[:hard]
        mixed = np.concatenate((damaged, source[hard:], blanks[rng.integers(len(blanks), size=blank)]))
        if singles is not None:
            # Replace one of the eight plain prints and one of the two blank negatives.
            # The hard stream, including the second exposure choices, remains identical.
            sample = glyphs[schedule_glyphs[step - 1]]
            source[n - 1] = sample["clean"]
            mixed[n - 1] = sample["view"]
            mixed[-1] = sample["empty"]
            sampled_labels[-1] = 0
            sampled_labels[-1, 0] = sample["label"]
            sampled_lengths[-1] = 1
        labels = to(sampled_labels)
        lens = to(sampled_lengths)
        optimizer.zero_grad(set_to_none=True)
        alignment = transfer = torch.zeros((), device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            if args.kd:
                with torch.no_grad():
                    ref = teacher.body(to(source)[:, None].float() / 255.0)
                    exact, peaks = verified(teacher.logits(ref[0]), ref[1], tau, labels, lens)
                    alignment = exact[:hard].sum()
            read = net(to(mixed)[:, None].float() / 255.0)
            pred = teacher.logits(read[0])
        ctc, neg = supervision(pred, labels, lens, blank)
        if args.kd:
            transfer = consistency(ref, (read[0][:n], read[1][:n]), peaks, exact)
        loss = ctc + 0.5 * neg + args.weight * transfer
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 2.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, weights, max(0.012, 6.0 / (6 + step)))
            good += torch.stack((loss, ctc, neg, transfer, alignment)).cpu().numpy()
        if step == 1 or step % 250 == 0 or step == args.steps:
            if not np.isfinite(good).all():
                raise ValueError("Non-finite training")
            stats = dict(
                step=step,
                loss=good[0] / step,
                ctc=good[1] / step,
                blank=good[2] / step,
                features=good[3] / step,
                aligned=int(good[4]),
            )
            history.append(stats)
            print(
                step,
                round(time.monotonic() - t, 1),
                *(round(z, 5) for z in (good[:4] / step)),
                int(good[4]),
                flush=True,
            )
    torch.save(dict(ema=ema.state_dict(), step=args.steps), out / "ema.pt")
    for f in ("chars.txt", "line_head.npz"):
        shutil.copyfile(PARENT / f, out / f)
    body = out / "line_body.onnx"
    distill_net.export_body(ema.cpu(), str(body), dict(head="line_head.npz", tau=tau))
    meta = dict(
        parent=PINS,
        body=digest(body),
        input=PIN,
        seed=SEED,
        source="reference" if args.reference_control else args.arm,
        checkpoint=digest(out / "ema.pt"),
        steps=args.steps,
        lr=args.lr,
        fonts=FONTS_SHA,
        extra=extra_pin,
        context=context_pin,
        candidates=len(originals),
        distinct=int(len(np.unique(ids))),
        hard=hard,
        clean=clean,
        blank=blank,
        scans=lock,
        distillation=args.kd,
        weight=args.weight if args.kd else 0,
        history=history,
        torch=str(torch.__version__),
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    if press is not None:
        meta["press"] = dict(press, distinct=int(seen.sum()))
    if singles is not None:
        meta["singles"] = singles
    dump(out / "transfer.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", choices=["paper", "uniform", "mixed"], default="paper")
    p.add_argument("--scans", action="store_true")
    p.add_argument("--press", action="store_true", help="Use verified second exposures of the same line IDs")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--context", action="store_true", help="Add independently labelled visual contrast lines")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=0.000095)
    p.add_argument("--kd", action="store_true")
    p.add_argument("--reference-control", action="store_true", help="Use paired originals for text rows")
    p.add_argument("--weight", type=float, default=1.4)
    p.add_argument("--singles", action="store_true", help="Pair isolated characters with empty ruled cells")
    args = p.parse_args()
    if args.singles and not args.press:
        p.error("--singles extends --press only")
    if args.press and (not args.context or args.arm != "mixed" or not args.kd):
        p.error("--press needs --context --arm mixed --kd")
    if args.context and (not args.extra or not args.scans):
        p.error("Use --context only with --scans and --extra")
    if args.reference_control and (args.kd or args.arm != "uniform"):
        p.error("Reference control requires --arm uniform without --kd")
    if args.steps < 32 or args.weight <= 0 or args.lr <= 0:
        p.error("Expected positive settings and at least 32 steps")
    train(args)
