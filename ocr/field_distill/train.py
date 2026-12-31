"""Fine tune two readers using paired noise and optionally supervised, aligned logit distillation."""

import argparse
import copy
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from field_audit.image import CHARS, MODEL, STRIDE, WIDTH
from field_audit.synth import fonts, print_pair
from field_audit.train import FieldNet, batches, export, measure

from . import cache
from .sources import COMPACT_SHA, FONTS_SHA, TEACHER_SHA, checked, digest, dump, read_json

SEED = 8694011
TEMP = 2.5


class Fresh(torch.utils.data.IterableDataset):
    """Identical random streams for each arm, regardless of the presence of a teacher."""

    def __init__(self, paths, size, variety, twins=0.0):
        self.paths = paths
        self.size = size
        self.variety = variety
        self.twins = twins

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        from .variety import balanced, diverse

        aug = (
            partial(print_pair, text_fn=partial(diverse, weight=self.variety)) if self.variety else print_pair
        )
        if self.twins:
            aug = partial(balanced, variety=self.variety, fraction=self.twins)
        return batches(
            self.paths,
            SEED + 1000 + (w.id if w else 0),
            self.size,
            native=True,
            compact=True,
            native_pair=aug,
        )


def sample(rows, reference_control=False):
    n = len(rows)
    x = torch.from_numpy(rows["image"].copy())[:, None]
    ref = torch.from_numpy(rows["reference"].copy())[:, None]
    tgt = torch.from_numpy(rows["label"].astype(np.int64))
    length = torch.from_numpy(rows["length"].astype(np.int64))
    reject = torch.from_numpy(rows["reject"].astype(np.float32))
    if reference_control:
        # Keep blank and rejection examples untouched. Only legible text
        # changes from a simulated scan to its aligned clean counterpart.
        eligible = (length > 0) & (reject == 0)
        x[eligible] = ref[eligible]
    den = np.zeros((n, WIDTH // STRIDE), dtype=np.float32)
    i, j = np.where(np.arange(24) < rows["length"][:, None])
    cx = rows["center"][i, j].clip(0.0, WIDTH // STRIDE - 1.01)
    px = cx.astype(int)
    np.add.at(den, (i, px), 1 - (cx - px))
    np.add.at(den, (i, px + 1), cx - px)
    return (x, tgt, length, torch.from_numpy(den), reject), ref


def verified_peaks(logits, score, tgt, lens, reject):
    """CTC greedy collapse and WHOLE transcript agreement. No partial or pseudo ground truth."""
    probs, ids = logits.float().softmax(-1).max(-1)
    peaks = (ids > 0) & (ids != F.pad(ids[:, :-1], (1, 0), value=0))
    positions = (peaks.long().cumsum(1) - 1).clamp(0, tgt.shape[1] - 1)
    chars = tgt.gather(1, positions)
    ok = ((~peaks) | ((chars == ids) & (probs >= 0.80))).all(1)
    ok &= (peaks.sum(1) == lens) & (lens > 0) & (reject == 0) & (score.sigmoid() < 0.10)
    return ok[:, None] & peaks


def soft_targets(logits):
    # Pool the non-blank evidence over ±2 CTC frames. Different networks can emit
    # the same character a few pixels apart. Blank timing is supervised only by CTC.
    odds = logits.float()[:, :, 1:] - logits.float()[:, :, :1]
    return F.max_pool1d(odds.transpose(1, 2), 5, stride=1, padding=2).transpose(1, 2) / TEMP


def distillation(student, teacher, peaks):
    # Compute over fixed-size tensors, then mask. Avoid a device synchronization per batch.
    target = soft_targets(teacher).softmax(-1)
    kl = F.kl_div(soft_targets(student).log_softmax(-1), target, reduction="none").sum(-1)
    return (kl * peaks).sum() * TEMP**2 / peaks.sum().clamp_min(1)


def transcription(logits, tgt, lens):
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    n = lens.clamp_min(0)
    ctc = F.ctc_loss(lp, tgt, torch.full_like(n, lp.size(0)), n, zero_infinity=True, reduction="none")
    return ((lens >= 0).to(logits.device) * ctc / n.to(logits.device).clamp_min(1)).mean()


def paired_transfer(peaks):
    """No soft labels for a contrast unless the teacher got both whole transcripts right."""
    ok = peaks.any(1).reshape(-1, 2).all(1)
    return peaks & ok.repeat_interleave(2)[:, None]


def pair_margin(logits, tgt, lens, reject):
    """Compare CTC likelihoods for one-letter rivals, without assuming equal emission times."""
    if len(logits) % 2 or len(logits) != len(tgt):
        raise ValueError("Unpaired outputs")
    n = lens.clamp_min(0)
    flip = torch.arange(len(n), device=n.device) ^ 1
    valid = (lens > 0) & (reject == 0) & (lens == lens[flip])
    weight = (valid & valid[flip]).to(logits.device)
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    # Compute the log odds of the entire sequence, summing over CTC alignments.
    losses = F.ctc_loss(
        torch.cat((lp, lp), dim=1),
        torch.cat((tgt, tgt[flip])),
        torch.full_like(n.repeat(2), lp.size(0)),
        torch.cat((n, n[flip])),
        reduction="none",
        zero_infinity=True,
    )
    own, rival = losses.chunk(2)
    value = F.softplus(2.0 + own - rival)
    return (value * weight).sum() / weight.sum().clamp_min(1)


def supervised(logits, density, rej, tgt, lens, den, reject):
    device = logits.device
    n = lens.clamp_min(0)
    keep = (lens >= 0).to(device)
    size = n.to(device).clamp_min(1)
    ctc = transcription(logits, tgt, lens)
    d = density.float()
    loc = F.binary_cross_entropy(d, den.to(device).clamp_max(1.0), reduction="none").sum(1)
    loc = (loc * keep / size).mean()
    count = (F.smooth_l1_loss(d.sum(1), n.to(device).float(), reduction="none") * keep).mean()
    reject_loss = F.binary_cross_entropy_with_logits(rej.float(), reject.to(device))
    return ctc + 0.5 * loc + 0.12 * count + 0.32 * reject_loss, ctc


def pretrained(path, compact):
    meta = read_json(MODEL / ("verify.json" if compact else "train.json"))
    sha = COMPACT_SHA if compact else TEACHER_SHA
    if meta["checkpoint_sha256"] != sha or meta["fonts_sha256"] != FONTS_SHA or meta["alphabet"] != CHARS:
        raise ValueError("Unexpected source checkpoint")
    model = FieldNet(compact=compact)
    ckpt = torch.load(checked(path, sha), weights_only=True, map_location="cpu")
    model.load_state_dict(ckpt["ema"], strict=True)
    return model


def schedule_pairs(pairs, steps, draw):
    """Shuffle intact contrast pairs. Prefixes match when testing two doses of the same set."""
    if pairs <= 0 or steps <= 0 or draw <= 0 or draw % 2:
        raise ValueError("Need positive steps and an even microprint dose")
    rng = np.random.default_rng(SEED + 493)
    n = steps * (draw // 2)
    ix = np.concatenate([rng.permutation(pairs) for _ in range(1 + (n - 1) // pairs)])[:n]
    return (ix[:, None] * 2 + np.arange(2)).reshape(steps, draw)


def train(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "train.json").exists():
        raise FileExistsError(out)
    strips, arm, corpus = cache.load(args.cache)
    if args.reference_control and (arm != "uniform" or args.teacher):
        raise ValueError("The reference control uses the uniform arm with no teacher")
    extra = None
    if args.microprint:
        from . import microprint

        micro, pin = microprint.load(args.microprint)
        extra = schedule_pairs(len(micro) // 2, args.steps, args.dose)
    if args.contrast:
        from . import contrast

        micro, contrast_meta, pin = contrast.load(args.contrast)
        extra = schedule_pairs(len(micro) // 2, args.steps, args.dose)
        contrasts = torch.zeros(3, device="cuda" if torch.cuda.is_available() else "cpu")
    paths = fonts()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    compact = args.arch == "compact"
    net = pretrained(args.student, compact).to(device).train()
    if args.context:
        from .context import Context

        net = Context(net).to(device).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    teacher = (
        pretrained(args.teacher, False).to(device).eval().requires_grad_(False) if args.teacher else None
    )
    torch.manual_seed(SEED)
    dl = torch.utils.data.DataLoader(
        Fresh(paths, args.batch - args.hard, args.variety, args.twins),
        batch_size=None,
        num_workers=args.workers,
        pin_memory=device == "cuda",
    )
    it = iter(dl)
    v = batches(paths, SEED + 3000, 64, native=True, compact=True)
    validation = [next(v) for _ in range(20)]
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.09)
    rng = np.random.default_rng(SEED)
    examples = args.hard * args.steps
    order = np.concatenate([rng.permutation(len(strips)) for _ in range((examples - 1) // len(strips) + 1)])
    order = order[:examples].reshape(args.steps, args.hard)
    steps, t = [], time.monotonic()
    sums = torch.zeros(6, device=device)
    print(
        arm, args.arch, "distillation", teacher is not None, "inputs", examples, "device", device, flush=True
    )
    for step in range(1, args.steps + 1):
        rows = strips[order[step - 1]]
        fresh = next(it)
        if extra is not None:
            # Only replace the same prefix of each fresh batch. Keep the paired-page
            # observations, all subsequent RNG draws, batch size and schedule unchanged.
            rows = np.concatenate((rows, micro[extra[step - 1]]))
            fresh = tuple(f[args.dose :] for f in fresh)
        hard, ref = sample(rows, args.reference_control)
        x, tgt, lens, den, reject = [torch.cat((a, b)) for a, b in zip(hard, fresh)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            inputs = x.to(device, non_blocking=True).float() / 255.0
            if args.context:
                logits, density, rej, local = net.train_outputs(inputs)
            else:
                logits, density, rej = net(inputs)
                local = logits
        loss, ctc = supervised(logits, density, rej, tgt, lens, den, reject)
        if args.context:
            # Keep a locally supervised visual path. The teacher sees only that path.
            loss = loss + 0.3 * (transcription(local, tgt, lens) - ctc)
        transfer = loss.new_zeros(())
        if teacher is not None:
            with torch.no_grad():
                # Use the original floating point EMA on the corresponding CLEAN image.
                ref_logits, _, score = teacher(ref.to(device).float() / 255.0)
                peaks = verified_peaks(
                    ref_logits, score, hard[1].to(device), hard[2].to(device), hard[4].to(device)
                )
                if args.contrast:
                    peaks[args.hard :] = paired_transfer(peaks[args.hard :])
                    contrasts[0] += peaks[args.hard :].any(1).sum()
                    good_rows = (hard[2][args.hard :] > 0) & (hard[4][args.hard :] == 0)
                    contrasts[1] += good_rows.reshape(-1, 2).all(1).sum().to(device)
                sums[3] += peaks.any(1).sum()
                sums[4] += peaks.sum()
            transfer = distillation(local[: len(rows)], ref_logits, peaks)
            loss = loss + args.weight * transfer
        if args.margin:
            sl = slice(args.hard, len(rows))
            contrast_loss = pair_margin(logits[sl], tgt[sl], lens[sl], reject[sl])
            contrasts[2] += contrast_loss.detach()
            loss = loss + args.margin * contrast_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            sums[0] += loss
            sums[1] += ctc
            sums[2] += transfer
            sums[5] += ((hard[2] > 0) & (hard[4] == 0)).sum().to(device)
            alpha = max(0.008, 5.0 / (5 + step))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), alpha)
            for a, b in zip(ema.buffers(), net.buffers()):
                if a.is_floating_point():
                    a.lerp_(b, alpha)
        if step % 500 == 0 or step == args.steps or step == 1:
            total, c, kd, yes, nch, available = sums.tolist()
            elapsed = round(time.monotonic() - t, 1)
            print(
                f"{step}/{args.steps} {elapsed}s loss={total / step:.5f} CTC={c / step:.5f} "
                f"KL={kd / step:.5f} aligned={int(yes)}/{int(available)}",
                flush=True,
            )
            if not np.isfinite(total):
                raise ValueError("Non-finite training loss")
        if step % 2000 == 0 or step == args.steps:
            metrics = measure(ema, validation, device)
            steps.append(dict(step=step, **metrics, cumulative_ctc=c / step, cumulative_kd=kd / step))
            print(metrics, flush=True)
            torch.save(dict(ema=ema.state_dict(), step=step, log=steps), out / "checkpoint.tmp")
            (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
    sha = export(ema, out, validation[0][0])
    info = dict(
        sha256=sha,
        fonts_sha256=FONTS_SHA,
        alphabet=CHARS,
        compact=compact,
        context=args.context,
        variety=args.variety,
        twins=args.twins,
        init_checkpoint_sha256=digest(args.student),
        steps=args.steps,
        batch=args.batch,
        hard=args.hard,
        seed=SEED,
        lr=args.lr,
        workers=args.workers,
        dev=steps,
        distinct_hard=int(len(np.unique(order))),
        data=dict(
            arm="reference" if args.reference_control else arm,
            risk=corpus["source"],
            paper=corpus["paper"],
            processed=corpus["totals"],
            cache=digest(args.cache / "cache.json"),
            strip_sha256=corpus["archive"],
        ),
        distillation=dict(
            teacher_checkpoint_sha256=TEACHER_SHA,
            selection="whole label, p>=0.80, reject<0.10",
            weight=args.weight,
            temperature=TEMP,
            eligible=int(available),
            aligned=int(yes),
            peaks=int(nch),
        )
        if teacher is not None
        else None,
        checkpoint_sha256=digest(out / "checkpoint.pt"),
        parameters=sum(p.numel() for p in net.parameters()),
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        numpy=np.__version__,
    )
    if args.contrast:
        aligned, pairs, loss = contrasts.tolist()
        info["contrast"] = dict(
            input=pin,
            dose=args.dose,
            draws=extra.size,
            distinct=len(np.unique(extra)),
            margin_weight=args.margin,
            margin=2.0 if args.margin else None,
            mean_loss=loss / args.steps,
            pairs=int(pairs),
            paired_teacher=int(aligned / 2),
            eligible=contrast_meta["eligible"],
        )
    elif extra is not None:
        info["microprint"] = dict(input=pin, dose=args.dose, draws=extra.size, distinct=len(np.unique(extra)))
    dump(out / "train.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("student", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--context", action="store_true")
    p.add_argument("--microprint", type=Path, help="Pinned fine-print paired training strips")
    p.add_argument("--contrast", type=Path, help="Registered single-character paired prints")
    p.add_argument(
        "--margin", type=float, choices=(0.0, 0.035), default=0.0, help="Paired CTC margin loss weight"
    )
    p.add_argument("--dose", type=int, default=0, help="Replace this many fresh samples by paired prints")
    p.add_argument("--reference-control", action="store_true", help="Use aligned originals for legible pairs")
    p.add_argument(
        "--variety", type=float, default=0, help="Fraction of native pairs with varied print conventions"
    )
    p.add_argument("--arch", choices=["compact", "full"], default="compact")
    p.add_argument("--twins", type=float, default=0.0, help="Fraction of native pairs differing by one glyph")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--hard", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.00055)
    p.add_argument("--weight", type=float, default=0.075)
    a = p.parse_args()
    if (
        not 0 <= a.variety <= 1
        or not 0 <= a.twins <= 1
        or not 0 < a.hard < a.batch
        or (a.batch - a.hard) % 2
        or bool(a.microprint or a.contrast) != bool(a.dose)
        or (a.microprint and a.contrast)
        or (a.margin and not a.contrast)
        or (
            (a.microprint or a.contrast)
            and (
                a.dose not in (8, 16)
                or a.batch - a.hard <= a.dose
                or a.reference_control
                or not a.teacher
                or not a.context
            )
        )
        or a.steps < 16
        or a.weight <= 0
    ):
        p.error("Require a nonempty even fresh batch, hard samples and positive weight")
    train(a)
