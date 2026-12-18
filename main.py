"""Command line interface. See README.md, or run:
python main.py {generate,attention,guard,soften,clip,noise,sail,frameloss,plot-frameloss,batch,compare} --help"""
import argparse
import csv
import json
import os
import re

import numpy as np
from PIL import Image

from attention import Controller, cross_layers, install, select_layers, short
from plots import (_loss_norm, frame_loss_summary, memorization_signals, plot_all, plot_frame_loss_heatmap,
                   plot_frame_loss_lines, plot_memorization_signals, token_labels, write_guard_summary,
                   write_soften_summary)
from sampler import load_pipeline, sample, save_gif


def video_args(p, out, prompt=True, out_help="output folder"):
    if prompt:
        p.add_argument("--prompt", required=True, help="text prompt")
    p.add_argument("--frames", type=int, default=16, help="number of video frames")
    p.add_argument("--steps", type=int, default=25, help="diffusion steps")
    p.add_argument("--height", type=int, default=512, help="video height in pixels (a multiple of 8)")
    p.add_argument("--width", type=int, default=512, help="video width in pixels (a multiple of 8)")
    p.add_argument("--seed", type=int, default=0, help="random seed of the initial noise")
    p.add_argument("--s", type=float, default=7.5, help="guidance scale (attraction scale in GUARD)")
    p.add_argument("--fps", type=int, default=8, help="frames per second of the saved GIF")
    p.add_argument("--out", default=out, help=out_help)


def guard_args(p, r_flag="--r"):
    p.add_argument(r_flag, dest="guard_r", type=float, default=2.0, help="GUARD repulsion scale (0 = CA attenuation only)")
    p.add_argument("--alpha", type=float, default=0.3, help="spiky logits are multiplied by alpha (1 = no attenuation)")
    p.add_argument("--tau", type=float, default=0.1, help="spike threshold on the z-score")
    p.add_argument("--blocks", default="down,mid", help="UNet parts whose cross-attention is attenuated: down,mid,up")
    p.add_argument("--ortho", action="store_true",
                   help="as the official code runs: remove the repulsion direction from the attraction direction "
                        "where they are almost parallel (cosine > 0.9); off = the paper's equation")


def soften_args(p, r_flag="--r"):
    p.add_argument("--temperature", "-T", type=float, default=1.2,
                   help="logits are divided by T before the softmax (> 1 = softer, 1 = no change, < 1 = sharper)")
    p.add_argument("--kinds", default="cross", help="kinds of attention layers to soften: cross,spatial,temporal")
    p.add_argument("--layers", default="down,mid",
                   help="prefixes of layer names to soften, e.g. down,mid or down1.attentions0,up3.motion")
    p.add_argument("--keep-sot", action="store_true",
                   help="cross-attention: keep the attention on <sot> and soften only the text tokens")
    p.add_argument(r_flag, dest="soften_r", type=float, default=0.0,
                   help="repulsion of softening from the normal prediction, as in GUARD (0 = plain CFG on the softened stream)")


def clip_args(p):
    p.add_argument("--clip-mode", choices=["pad", "mask"], default="pad",
                   help="pad: pad the prompt with '!' instead of <eot> and set v_eot to 0; mask: set part of v_pad to 0")
    p.add_argument("--keep-eot", action="store_true", help="pad mode: keep v_eot (only replace the padding token)")
    p.add_argument("--mask-ratio", type=float, default=0.7,
                   help="mask mode: share of the padding embeddings (the ones right after <eot>) set to 0")


def noise_args(p):
    p.add_argument("--noise-mode", choices=["batch", "sample"], default="sample",
                   help="batch: batch-wise adjustment (Algorithm 1, delayed CFG); sample: per-sample AdamW adjustment")
    p.add_argument("--rho", type=float, default=50.0, help="batch: sharpness radius rho (per frame)")
    p.add_argument("--gamma", type=float, default=0.7, help="batch: adjustment strength gamma~")
    p.add_argument("--adj-iters", type=int, default=2, help="batch: number of adjustments M")
    p.add_argument("--lr", type=float, default=0.01, help="sample: AdamW learning rate")
    p.add_argument("--target", type=float, default=0.2,
                   help="sample: adjust until every frame has ||eps_cond - eps_null|| <= target")
    p.add_argument("--max-iters", type=int, default=100, help="sample: at most this many AdamW steps")
    p.add_argument("--cfg-start", type=float, default=None,
                   help="apply CFG only at timesteps t <= this, unconditional before (default: 900 for batch, "
                        "from the start for sample; 1000 = from the start)")


def update_arg(p):
    p.add_argument("--update-frames", choices=["all", "above"], default="all",
                   help="all: every optimizer step changes all frames; above: only the frames whose loss is still "
                        "above the target / threshold (the loss stays the sum over all frames)")


def noise_controller(args, update_frames="all"):
    cfg_start = args.cfg_start if args.cfg_start is not None else (900.0 if args.noise_mode == "batch" else None)
    if update_frames == "above" and args.noise_mode != "sample":
        raise SystemExit("updating only the frames above the target needs --noise-mode sample")
    return Controller(num_streams=2, noise_mode=args.noise_mode, rho=args.rho, gamma=args.gamma,
                      adj_iters=args.adj_iters, lr=args.lr, target=args.target, max_iters=args.max_iters,
                      cfg_start=cfg_start, update_frames=update_frames)


def sail_args(p):
    p.add_argument("--sail-thres", type=float, default=None,
                   help="stop when every frame has ||eps~(x + d)|| + alpha*||x|| <= this (default: alpha*sqrt(latent "
                        "size per frame) + 0.65, i.e. 7.05 at 512x512, 3.85 at 256x256; paper: 8.2 for SD images, see README)")
    p.add_argument("--sail-lr", type=float, default=0.05, help="Adam learning rate (official code: 0.05)")
    p.add_argument("--sail-alpha", type=float, default=0.05, help="weight of the Gaussian term alpha*||x|| (SD v1: 0.05)")
    p.add_argument("--sail-steps", type=int, default=10, help="Adam steps per initial noise (official code: 10)")
    p.add_argument("--sail-rounds", type=int, default=3, help="initial noises to try (seed, seed+1, ...)")
    p.add_argument("--sail-diff-thres", type=float, default=None,
                   help="sail_diff (the paper's finite difference): stop when every frame has ||eps~(x + d) - eps~(x)|| + "
                        "alpha*||x|| <= this (default: alpha*sqrt(latent size per frame) + 0.5, i.e. 6.9 at 512x512, 3.7 at "
                        "256x256, see README); --sail-lr, --sail-alpha, --sail-steps and --sail-rounds are shared with sail")


def schedule_arg(p):
    p.add_argument("--r-schedule", choices=["cosine", "constant"], default="cosine",
                   help="cosine: r decays to 0 over the steps (official GUARD code); constant: fixed r (paper Eq. 5)")


def soften_layers(args, unet):
    layers = select_layers(unet, args.kinds.split(","), args.layers.split(","))
    if not layers:
        raise SystemExit(f"no attention layer matches --kinds {args.kinds} --layers {args.layers}")
    print(f"softening {len(layers)} layers with T = {args.temperature}: " + ", ".join(short(n) for n in layers))
    return layers


# SAIL and its variants: which loss (sampler.sail). sail: ||eps~(x + d)|| + alpha ||x|| (official code);
# sail_diff: ||eps~(x + d) - eps~(x)|| + alpha ||x|| (the paper's finite difference, plain norms).
SAIL_EXPERIMENTS = {"sail": "code", "sail_above": "code", "sail_diff": "diff", "sail_diff_above": "diff"}


# GUARD and its variants: how the frames of a video enter the spike detector (attention.Processor.attenuated).
# None: the --spike-frames of the single `guard` command ("each" in `batch`).
GUARD_SPIKE_FRAMES = {"guard": None, "guard_framemax": "all", "guard_framepeak": "peak"}


def experiment(name, args, unet, soft_layers=()):
    """Controller and repulsion scale r of one experiment: normal (plain AnimateDiff), guard (and its variants
    guard_framemax, guard_framepeak), soften, clip, noise or sail."""
    if name == "normal":  # no recording, no attenuation = plain AnimateDiff
        return Controller(num_streams=2), 0.0
    if name in GUARD_SPIKE_FRAMES:
        layers = cross_layers(unet, args.blocks.split(","))
        spike_frames = GUARD_SPIKE_FRAMES[name] or getattr(args, "spike_frames", "each")
        return Controller(num_streams=3, guard_layers=layers, tau=args.tau, alpha=args.alpha,
                          ortho=args.ortho, spike_frames=spike_frames), args.guard_r
    # noise / sail: every optimizer step changes all frames (or the --update-frames of the single commands);
    # noise_above / sail_above: only the frames still above the target / threshold
    update = "above" if name.endswith("_above") else getattr(args, "update_frames", "all")
    if name in SAIL_EXPERIMENTS:  # only the initial noise changes
        loss = SAIL_EXPERIMENTS[name]  # sail: the official code's loss; sail_diff: the paper's finite difference
        return Controller(num_streams=2, sail=True, sail_loss=loss,
                          sail_thres=args.sail_diff_thres if loss == "diff" else args.sail_thres, sail_lr=args.sail_lr,
                          sail_alpha=args.sail_alpha, sail_steps=args.sail_steps, sail_rounds=args.sail_rounds,
                          update_frames=update), 0.0
    if name in ("noise", "noise_above"):  # only the initial noise changes (and CFG may start later)
        return noise_controller(args, update), 0.0
    if name == "clip":  # only the prompt's text embeddings change; normal attention and CFG
        return Controller(num_streams=2, clip_mode=args.clip_mode, mask_eot=not args.keep_eot,
                          mask_ratio=args.mask_ratio), 0.0
    return Controller(num_streams=3 if args.soften_r > 0 else 2, soft_layers=soft_layers,
                      temperature=args.temperature, keep_sot=args.keep_sot), args.soften_r


def run_generate(args, pipe):
    """One video from one prompt with plain AnimateDiff (normal CFG, no mitigation), saved as the GIF --out."""
    ctrl, _ = experiment("normal", args, pipe.unet)
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, args.frames, args.steps, args.height, args.width, args.seed, args.s)
    save_gif(frames, args.out, args.fps)
    print(f"written: {args.out}")


def run_attention(args, pipe):
    """Normal CFG generation while recording the attention maps of the prompt stream, then plot them."""
    labels, eot = token_labels(pipe.tokenizer, args.prompt)
    ctrl = Controller(num_streams=2, record=True)
    ctrl.eot = eot  # also record the share of attention on <eot> + padding
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, args.frames, args.steps, args.height, args.width, args.seed, args.s)
    save_gif(frames, os.path.join(args.out, "video.gif"), args.fps)

    # Signals to compare memorized and non-memorized prompts (see also the "compare" command).
    signals = memorization_signals(ctrl, frames, args.prompt)
    with open(os.path.join(args.out, "memorization_signals.json"), "w") as f:
        json.dump(signals, f)
    plot_memorization_signals([(os.path.basename(os.path.normpath(args.out)), signals)],
                              os.path.join(args.out, "memorization_signals.png"))
    steps = [int(t) for t in args.plot_steps.split(",")] if args.plot_steps else None  # None = all steps
    plot_all(ctrl.maps, labels, eot, args.tau, (args.height // 8, args.width // 8), args.out, steps)


def run_clip(args, pipe):
    """CLIP-embedding mitigation (Kim & No), and optionally the plain CFG video for comparison."""
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    if args.baseline:
        plain, _ = experiment("normal", args, pipe.unet)
        install(pipe.unet, plain)
        baseline = sample(pipe, args.prompt, plain, *common)
        save_gif(baseline, os.path.join(args.out, "baseline.gif"), args.fps)
    ctrl, _ = experiment("clip", args, pipe.unet)
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, *common)
    save_gif(frames, os.path.join(args.out, "clip.gif"), args.fps)
    if args.baseline:  # baseline | clip next to each other
        both = [Image.fromarray(np.hstack([a, b])) for a, b in zip(baseline, frames)]
        save_gif(both, os.path.join(args.out, "baseline_vs_clip.gif"), args.fps)
    print(f"done: {args.out}")


def run_noise(args, pipe):
    """Initial-noise adjustment (Han et al.), and optionally the plain CFG video (same seed) for comparison."""
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    if args.baseline:
        plain, _ = experiment("normal", args, pipe.unet)
        install(pipe.unet, plain)
        baseline = sample(pipe, args.prompt, plain, *common)
        save_gif(baseline, os.path.join(args.out, "baseline.gif"), args.fps)
    ctrl, _ = experiment("noise", args, pipe.unet)
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, *common)
    save_gif(frames, os.path.join(args.out, "noise.gif"), args.fps)
    log = ctrl.noise_log[0]
    before, after = log["before"], log["after"]
    steps = log.get("steps")
    write_json(os.path.join(args.out, "noise.json"), dict(log, prompt=args.prompt))
    if args.noise_mode == "sample":
        plot_frame_loss_heatmap(log, os.path.join(args.out, "noise_frame_loss.png"),
                                f"noise ({args.update_frames} frames): {args.prompt}")
    with open(os.path.join(args.out, "noise_adjustment.txt"), "w") as f:
        f.write(f"mode {args.noise_mode}, CFG from timestep {ctrl.cfg_start or 'the start'}"
                + (f", {steps} AdamW steps" if args.noise_mode == "sample" else "") + "\n"
                "||eps_cond - eps_null|| at the first step, per frame, before -> after the adjustment:\n")
        f.writelines(f"  frame {i:2d}: {b:.3f} -> {a:.3f}\n" for i, (b, a) in enumerate(zip(before, after)))
    if args.baseline:  # baseline | adjusted noise next to each other
        both = [Image.fromarray(np.hstack([a, b])) for a, b in zip(baseline, frames)]
        save_gif(both, os.path.join(args.out, "baseline_vs_noise.gif"), args.fps)
    print(f"done: {args.out}")


def run_sail(args, pipe):
    """SAIL (Jeon et al.), and optionally the plain CFG video (same seed) for comparison."""
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    if args.baseline:
        plain, _ = experiment("normal", args, pipe.unet)
        install(pipe.unet, plain)
        baseline = sample(pipe, args.prompt, plain, *common)
        save_gif(baseline, os.path.join(args.out, "baseline.gif"), args.fps)
    ctrl, _ = experiment("sail_diff" if args.sail_loss == "diff" else "sail", args, pipe.unet)
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, *common)
    save_gif(frames, os.path.join(args.out, "sail.gif"), args.fps)
    write_json(os.path.join(args.out, "sail.json"), dict(ctrl.sail_log[0], prompt=args.prompt))
    plot_frame_loss_heatmap(ctrl.sail_log[0], os.path.join(args.out, "sail_frame_loss.png"),
                            f"SAIL ({args.sail_loss} loss, {args.update_frames} frames): {args.prompt}")
    if args.baseline:  # baseline | SAIL next to each other
        both = [Image.fromarray(np.hstack([a, b])) for a, b in zip(baseline, frames)]
        save_gif(both, os.path.join(args.out, "baseline_vs_sail.gif"), args.fps)
    print(f"done: {args.out}")


def write_json(path, data):
    tmp = f"{path}.{os.getpid()}.tmp"  # renamed when complete
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


FRAMELOSS_VARIANTS = ["noise", "noise_above", "sail", "sail_above", "sail_diff", "sail_diff_above"]
FRAMELOSS_DEFAULT = ["noise", "noise_above", "sail", "sail_above"]


def plot_frame_loss_logs(named, out):
    """named: list of (name, log). A heatmap per log (one colour scale per threshold, so the variants of one method
    can be compared cell by cell), the lines of all logs in one figure, and a summary table."""
    by_threshold = {}
    for _, log in named:
        by_threshold.setdefault(log["threshold"], []).append(log)
    for name, log in named:
        plot_frame_loss_heatmap(log, os.path.join(out, f"{name}_frame_loss.png"),
                                f"{name} ({log['update_frames']} frames): {log.get('prompt', '')}",
                                norm=_loss_norm(by_threshold[log["threshold"]]))
        print(f"written: {os.path.join(out, name + '_frame_loss.png')}")
    if len(named) <= 24:  # one panel per log
        plot_frame_loss_lines(named, os.path.join(out, "frame_loss_lines.png"))
    rows = [dict(variant=name, **frame_loss_summary(log)) for name, log in named]
    with open(os.path.join(out, "frame_loss_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    print(f"written: {os.path.join(out, 'frame_loss_summary.csv')}"
          + (f", {os.path.join(out, 'frame_loss_lines.png')}" if len(named) <= 24 else " (no lines figure: > 24 logs)"))


def run_frameloss(args, pipe):
    """noise and SAIL on one prompt, each with both update rules (all frames / only frames above the threshold),
    from the same seed: videos, per-step per-frame loss logs, and their plots."""
    variants = args.variants.split(",")
    if not set(variants) <= set(FRAMELOSS_VARIANTS):
        raise SystemExit(f"--variants must be a list of {','.join(FRAMELOSS_VARIANTS)}")
    if args.noise_mode != "sample" and any(v.startswith("noise") for v in variants):
        raise SystemExit("the per-frame loss needs a target: use --noise-mode sample")
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    if args.baseline:
        plain, _ = experiment("normal", args, pipe.unet)
        install(pipe.unet, plain)
        save_gif(sample(pipe, args.prompt, plain, *common), os.path.join(args.out, "normal.gif"), args.fps)
    named = []
    for name in variants:
        ctrl, _ = experiment(name, args, pipe.unet)
        install(pipe.unet, ctrl)
        save_gif(sample(pipe, args.prompt, ctrl, *common), os.path.join(args.out, f"{name}.gif"), args.fps)
        log = dict((ctrl.sail_log if ctrl.sail else ctrl.noise_log)[0], prompt=args.prompt)
        write_json(os.path.join(args.out, f"{name}.json"), log)
        named.append((name, log))
    plot_frame_loss_logs(named, args.out)
    print(f"done: {args.out}")


def run_plot_frameloss(args):
    """Plot saved logs again (no model needed): the JSON files of frameloss, noise, sail, or of a batch folder."""
    files = []
    for p in args.paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".json") and f != "settings.json")
        else:
            files.append(p)
    named = []
    for path in files:
        with open(path) as f:
            log = json.load(f)
        if "trace" not in log:
            print(f"skipped (no per-step trace): {path}")
            continue
        folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
        stem = os.path.splitext(os.path.basename(path))[0]
        named.append((stem if stem in FRAMELOSS_VARIANTS else f"{folder}_{stem}", log))
    if not named:
        raise SystemExit("no log with a per-step trace found")
    out = args.save_to or os.path.dirname(os.path.abspath(files[0]))
    os.makedirs(out, exist_ok=True)
    plot_frame_loss_logs(named, out)


def run_compare(args):
    """Overlay the memorization signals of several `attention` runs in one figure (no model needed)."""
    runs = []
    for d in args.dirs:
        path = os.path.join(d, "memorization_signals.json")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: run `python main.py attention ... --out {d}` first")
        with open(path) as f:
            runs.append((os.path.basename(os.path.normpath(d)), json.load(f)))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plot_memorization_signals(runs, args.out)
    print(f"written: {args.out}")


def run_guard(args, pipe):
    """CA-in-GUARD generation (and optionally the plain CFG video with the same seed for comparison)."""
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    if args.baseline:
        plain, _ = experiment("normal", args, pipe.unet)
        install(pipe.unet, plain)
        baseline = sample(pipe, args.prompt, plain, *common)
        save_gif(baseline, os.path.join(args.out, "baseline.gif"), args.fps)

    ctrl, r = experiment("guard", args, pipe.unet)
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, *common, r=r, r_schedule=args.r_schedule)
    save_gif(frames, os.path.join(args.out, "guard.gif"), args.fps)

    labels, _ = token_labels(pipe.tokenizer, args.prompt)
    write_guard_summary(ctrl.spikes, labels, os.path.join(args.out, "attenuated_tokens.txt"))
    if args.baseline:  # baseline | GUARD next to each other
        both = [Image.fromarray(np.hstack([a, b])) for a, b in zip(baseline, frames)]
        save_gif(both, os.path.join(args.out, "baseline_vs_guard.gif"), args.fps)
    print(f"done: {args.out}")


def run_soften(args, pipe):
    """Temperature-softened attention in the chosen layers (and optionally the plain CFG video for comparison).
    With r > 0 the softened prediction is also pushed away from the normal one, as in GUARD (3 streams)."""
    layers = soften_layers(args, pipe.unet)
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    if args.baseline:
        plain, _ = experiment("normal", args, pipe.unet)
        install(pipe.unet, plain)
        baseline = sample(pipe, args.prompt, plain, *common)
        save_gif(baseline, os.path.join(args.out, "baseline.gif"), args.fps)

    ctrl, r = experiment("soften", args, pipe.unet, layers)
    install(pipe.unet, ctrl)
    frames = sample(pipe, args.prompt, ctrl, *common, r=r, r_schedule=args.r_schedule)
    save_gif(frames, os.path.join(args.out, "soft.gif"), args.fps)

    write_soften_summary(ctrl.soft_stats, layers, args.temperature, args.keep_sot,
                         os.path.join(args.out, "softened_layers.txt"))
    if args.baseline:  # baseline | softened next to each other
        both = [Image.fromarray(np.hstack([a, b])) for a, b in zip(baseline, frames)]
        save_gif(both, os.path.join(args.out, "baseline_vs_soft.gif"), args.fps)
    print(f"done: {args.out}")


# The options that change the videos of one experiment only. Every other option (model, size, seed, guidance, ...)
# changes the videos of all of them.
EXPERIMENT_SETTINGS = {
    "normal": [],
    "guard": ["guard_r", "alpha", "tau", "blocks", "ortho", "r_schedule"],
    "soften": ["temperature", "kinds", "layers", "keep_sot", "soften_r", "r_schedule"],
    "clip": ["clip_mode", "keep_eot", "mask_ratio"],
    "noise": ["noise_mode", "rho", "gamma", "adj_iters", "lr", "target", "max_iters", "cfg_start"],
    "sail": ["sail_thres", "sail_lr", "sail_alpha", "sail_steps", "sail_rounds"],
    "sail_diff": ["sail_diff_thres", "sail_lr", "sail_alpha", "sail_steps", "sail_rounds"],
}
# GUARD with the spikes found on the max over the frames of a video: attenuated in all its frames / in the peak frame
EXPERIMENT_SETTINGS["guard_framemax"] = EXPERIMENT_SETTINGS["guard"]
EXPERIMENT_SETTINGS["guard_framepeak"] = EXPERIMENT_SETTINGS["guard"]
# the same methods, but each optimizer step changes only the frames above the target / threshold
EXPERIMENT_SETTINGS["noise_above"] = EXPERIMENT_SETTINGS["noise"]
EXPERIMENT_SETTINGS["sail_above"] = EXPERIMENT_SETTINGS["sail"]
EXPERIMENT_SETTINGS["sail_diff_above"] = EXPERIMENT_SETTINGS["sail_diff"]
EXPERIMENTS = list(EXPERIMENT_SETTINGS)
# Threshold variants: sail_t3.7 / sail_above_t3.7 are sail / sail_above with --sail-thres 3.7 (sail_diff_t<T> /
# sail_diff_above_t<T>: with --sail-diff-thres T), noise_t0.5 /
# noise_above_t0.5 are noise / noise_above with --target 0.5, each in its own folder (<out>/sail_t3.7/), so that several
# thresholds can be compared on the same captions. The same rule is in memorization_eval.py (THRESHOLD_VARIANT), which
# measures them.
THRESHOLD_VARIANT = re.compile(r"^(noise|noise_above|sail|sail_above|sail_diff|sail_diff_above)_t(\d+(?:\.\d+)?)$")
THRESHOLD_ARG = {"noise": "target", "noise_above": "target", "sail": "sail_thres", "sail_above": "sail_thres",
                 "sail_diff": "sail_diff_thres", "sail_diff_above": "sail_diff_thres"}


def split_experiment(name, args):
    """(base experiment, the arguments of this experiment): sail_t3.7 -> ("sail", args with sail_thres 3.7),
    noise_t0.5 -> ("noise", args with target 0.5)."""
    match = THRESHOLD_VARIANT.match(name)
    if not match:
        return name, args
    base = match.group(1)
    return base, argparse.Namespace(**{**vars(args), THRESHOLD_ARG[base]: float(match.group(2))})
OWN_SETTINGS = {k for keys in EXPERIMENT_SETTINGS.values() for k in keys}
NOT_SETTINGS = ["start", "end", "batch_size", "experiments", "shard"]  # args that do not change the generated videos
PATHS = ["csv", "out"]  # stored in settings.json, but may change (moved folder, sheet split into files)


def has_videos(folder):
    return os.path.isdir(folder) and any(f.endswith(".gif") and not f.endswith(".tmp.gif") for f in os.listdir(folder))


def check_settings(args, experiments):
    """settings.json keeps the settings the videos in args.out were made with, so that a continued run cannot mix
    videos made with different settings:
      - the common settings (model, size, seed, guidance, ...) must always be the same: the methods are compared with
        the normal videos of the same folder;
      - the settings of one method (e.g. soften's temperature) only have to be the same if its folder already has
        videos. To run a method again with other settings, move its videos away first (see README, section 10).
    The file has a "common" part and one part per experiment. Older files (one flat dict, from before this was per
    experiment) are read as: every experiment was made with those settings."""
    path = os.path.join(args.out, "settings.json")
    current = {k: v for k, v in vars(args).items() if k not in NOT_SETTINGS}
    common = {k: v for k, v in current.items() if k not in OWN_SETTINGS}
    own = {}
    for e in experiments:
        base, e_args = split_experiment(e, args)
        own[e] = {k: vars(e_args)[k] for k in EXPERIMENT_SETTINGS[base]}
    stored = {"common": {}, "experiments": {}}
    if os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)
        if "common" not in stored:  # older flat file
            stored = {"common": {k: v for k, v in stored.items() if k not in OWN_SETTINGS},
                      "experiments": {e: {k: stored[k] for k in keys if k in stored}
                                      for e, keys in EXPERIMENT_SETTINGS.items()}}

    def changes(new, old):  # options added later are missing from old files
        return ", ".join(f"{k} {old[k]} -> {new[k]}" for k in new if k not in PATHS and k in old and new[k] != old[k])

    changed = changes(common, stored["common"])
    if changed:
        raise SystemExit(f"{args.out} was made with other settings ({changed}); use another --out")
    for e in experiments:
        changed = changes(own[e], stored["experiments"].get(e, {}))
        if changed and has_videos(os.path.join(args.out, e)):
            raise SystemExit(f"{os.path.join(args.out, e)}/ has videos made with other {e} settings ({changed}). "
                             f"To make new ones, move that folder away first (README, section 10), or use another --out")
    stored["common"] = common
    stored["experiments"].update(own)
    # Written under another name first, then renamed: with --shard, several processes start at the same time, and one
    # could otherwise read the file while another is writing it (empty file -> JSONDecodeError).
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(stored, f, indent=2)
    os.replace(tmp, path)


def run_batch(args, pipe):
    """Run the chosen experiments on the prompts of a CSV sheet (columns "index" and "caption").
    Each video is saved as <out>/<experiment>/<index>.gif. Videos that already exist are skipped, so a stopped
    run can be continued, and a sheet can be split into parts with --start/--end."""
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"index", "caption"} <= set(reader.fieldnames or []):
            raise SystemExit(f"{args.csv} needs the columns 'index' and 'caption' (found: {reader.fieldnames})")
        rows = [(row["index"].strip().replace("/", "_"), row["caption"].strip()) for row in reader]
    indices = [i for i, _ in rows]
    if len(set(indices)) != len(indices):
        raise SystemExit(f"{args.csv} has repeated values in the 'index' column; they are used as file names")
    rows = [(i, c) for i, c in rows[args.start:args.end] if c]  # rows with an empty caption are skipped
    if args.shard:  # every N-th row from row K: N processes go down the sheet together, in its order
        k, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit("--shard must be K/N with 0 <= K < N, e.g. 0/4")
        rows = rows[k::n]
    experiments = args.experiments.split(",")
    bases = {e: split_experiment(e, args)[0] for e in experiments}
    if not set(bases.values()) <= set(EXPERIMENTS):
        raise SystemExit(f"--experiments must be a list of {','.join(EXPERIMENTS)}, or of noise_t<target>, "
                         f"noise_above_t<target>, sail_t<threshold>, sail_above_t<threshold>, sail_diff_t<threshold>, "
                         f"sail_diff_above_t<threshold>")

    needs_target = [e for e, base in bases.items() if base == "noise_above" or (base == "noise" and e != base)]
    if needs_target and args.noise_mode != "sample":
        raise SystemExit(f"{','.join(needs_target)} need --noise-mode sample (the batch-wise mode has no target)")
    check_settings(args, experiments)  # continuing a run with other settings would mix experiments

    layers = soften_layers(args, pipe.unet) if "soften" in experiments else ()
    for name in experiments:
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
    gif = lambda name, index: os.path.join(args.out, name, f"{index}.gif")
    common = (args.frames, args.steps, args.height, args.width, args.seed, args.s)
    print(f"{len(rows)} prompts x {len(experiments)} experiments -> {args.out}")

    for b in range(0, len(rows), args.batch_size):
        batch = rows[b:b + args.batch_size]
        for name in experiments:
            todo = [(i, c) for i, c in batch if not os.path.exists(gif(name, i))]
            if not todo:
                continue
            print(f"[{b + len(batch)}/{len(rows)}] {name}: index " + ", ".join(i for i, _ in todo))
            base, e_args = split_experiment(name, args)  # sail_t3.7 / noise_t0.5: with its own threshold / target
            ctrl, r = experiment(base, e_args, pipe.unet, layers)  # a new controller per batch: nothing piles up
            install(pipe.unet, ctrl)
            videos = sample(pipe, [c for _, c in todo], ctrl, *common, r=r, r_schedule=args.r_schedule)
            logs = ctrl.sail_log if ctrl.sail else ctrl.noise_log  # noise / SAIL: per-frame loss at every step
            for (i, c), log in zip(todo, logs):  # <index>.json next to the GIF, written first
                write_json(os.path.join(args.out, name, f"{i}.json"), dict(log, index=i, prompt=c))
            for (i, _), frames in zip(todo, videos):  # written under another name first: a GIF that exists is complete
                save_gif(frames, gif(name, i) + ".tmp.gif", args.fps)
                os.replace(gif(name, i) + ".tmp.gif", gif(name, i))
    print(f"done: {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Exploring memorization mitigation for AnimateDiff: attention plots, memorization signals and mitigation experiments (GUARD, soften, CLIP embeddings, initial noise)")
    parser.add_argument("--model", default=None, help="folder of a model fine-tuned with finetune.py (default: the original AnimateDiff)")
    sub = parser.add_subparsers(dest="command", required=True)

    ge = sub.add_parser("generate", help="generate one video from a prompt (plain AnimateDiff, no mitigation)",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    video_args(ge, "outputs/generate/video.gif", out_help="GIF file to write (its folder is created)")

    a = sub.add_parser("attention", help="generate a video (normal CFG), plot all attention maps and mark spikes")
    video_args(a, "outputs/attention")
    a.add_argument("--tau", type=float, default=3.0, help="spike threshold on the z-score")
    a.add_argument("--plot-steps", default=None, help="diffusion steps to plot, e.g. 0,12,24 (default: all)")

    g = sub.add_parser("guard", help="generate a video with CA-in-GUARD")
    video_args(g, "outputs/guard")
    guard_args(g)
    schedule_arg(g)
    g.add_argument("--spike-frames", choices=["each", "all", "peak"], default="each",
                   help="each: spikes found and attenuated in every frame on its own; all: found on the max over the "
                        "frames, attenuated in all frames (batch: guard_framemax); peak: found on the max over the "
                        "frames, attenuated only in the frame where the token peaks (batch: guard_framepeak)")
    g.add_argument("--baseline", action="store_true", help="also generate the plain AnimateDiff video (same seed)")

    t = sub.add_parser("soften", help="generate a video with temperature-softened attention in chosen layers")
    video_args(t, "outputs/soften")
    soften_args(t)
    schedule_arg(t)
    t.add_argument("--baseline", action="store_true", help="also generate the plain AnimateDiff video (same seed)")

    b = sub.add_parser("batch", help="run normal / guard / soften / clip / noise / sail on every prompt of a CSV sheet")
    video_args(b, "outputs/batch", prompt=False)
    b.add_argument("--csv", required=True, help="CSV file with the columns 'index' and 'caption'")
    b.add_argument("--experiments", default="normal,guard,soften,clip,noise,sail",
                   help="any of normal,guard,soften,clip,noise,sail,guard_framemax,guard_framepeak,noise_above,sail_above,"
                        "sail_diff,sail_diff_above (sail_diff: SAIL with the paper's loss ||eps~(x + d) - eps~(x)|| + alpha ||x||; "
                        "guard_framemax / guard_framepeak: GUARD's spikes found on the max over the frames, attenuated "
                        "in all frames / only in the frame where the token peaks; _above: each optimizer step changes "
                        "only the frames above the target / threshold; sail_t3.7, sail_above_t3.7: sail / sail_above with "
                        "--sail-thres 3.7, in its own folder <out>/sail_t3.7/; noise_t0.5, noise_above_t0.5: noise / "
                        "noise_above with --target 0.5; sail_diff_t3.6: sail_diff with --sail-diff-thres 3.6)")
    b.add_argument("--start", type=int, default=0, help="first CSV row to run (0 = first data row)")
    b.add_argument("--end", type=int, default=None, help="stop before this CSV row (default: the end of the sheet)")
    b.add_argument("--batch-size", type=int, default=1, help="prompts generated together in one UNet pass")
    b.add_argument("--shard", default=None,
                   help="K/N: only every N-th row from row K (of --start..--end), to run N processes on N GPUs, e.g. 0/4")
    guard_args(b, r_flag="--guard-r")
    soften_args(b, r_flag="--soften-r")
    clip_args(b)
    noise_args(b)
    sail_args(b)
    schedule_arg(b)

    k = sub.add_parser("clip", help="generate a video with the CLIP-embedding mitigation (pad with '!' / mask v_pad)")
    video_args(k, "outputs/clip")
    clip_args(k)
    k.add_argument("--baseline", action="store_true", help="also generate the plain AnimateDiff video (same seed)")

    n = sub.add_parser("noise", help="generate a video from adjusted initial noise (batch-wise / per-sample)")
    video_args(n, "outputs/noise")
    noise_args(n)
    update_arg(n)
    n.add_argument("--baseline", action="store_true", help="also generate the plain AnimateDiff video (same seed)")

    sl = sub.add_parser("sail", help="generate a video from sharpness-aware initial noise (SAIL)")
    video_args(sl, "outputs/sail")
    sail_args(sl)
    sl.add_argument("--sail-loss", choices=["code", "diff"], default="code",
                    help="code: ||eps~(x + d)|| + alpha ||x|| (official code); diff: ||eps~(x + d) - eps~(x)|| + alpha ||x|| "
                         "(the paper's finite difference, plain norms; threshold --sail-diff-thres)")
    update_arg(sl)
    sl.add_argument("--baseline", action="store_true", help="also generate the plain AnimateDiff video (same seed)")

    fl = sub.add_parser("frameloss", help="noise and SAIL on one prompt, updating all frames / only the frames above "
                                          "the threshold: videos, and every frame's loss at every optimizer step")
    video_args(fl, "outputs/frameloss")
    noise_args(fl)
    sail_args(fl)
    fl.add_argument("--variants", default=",".join(FRAMELOSS_DEFAULT), help=f"any of {','.join(FRAMELOSS_VARIANTS)}")
    fl.add_argument("--baseline", action="store_true", help="also generate the plain AnimateDiff video (same seed)")

    pf = sub.add_parser("plot-frameloss", help="plot saved per-frame loss logs again (JSON files or folders)")
    pf.add_argument("paths", nargs="+", help="JSON logs, or folders of them (e.g. outputs/batch/noise_above)")
    pf.add_argument("--save-to", default=None, help="folder of the figures (default: the folder of the first log)")

    c = sub.add_parser("compare", help="overlay the memorization signals of several attention runs")
    c.add_argument("dirs", nargs="+", help="output folders of the attention command")
    c.add_argument("--out", default="outputs/compare.png", help="figure to write")

    args = parser.parse_args()
    if args.command == "compare":  # only reads JSON files: no model is loaded
        return run_compare(args)
    if args.command == "plot-frameloss":
        return run_plot_frameloss(args)
    if args.command == "generate":  # --out is the GIF file
        if not args.out.lower().endswith(".gif"):
            raise SystemExit(f"--out must be a .gif file (got {args.out})")
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    else:
        os.makedirs(args.out, exist_ok=True)
    pipe = load_pipeline(model=args.model)
    if args.command == "generate":
        run_generate(args, pipe)
    elif args.command == "attention":
        run_attention(args, pipe)
    elif args.command == "guard":
        run_guard(args, pipe)
    elif args.command == "sail":
        run_sail(args, pipe)
    elif args.command == "noise":
        run_noise(args, pipe)
    elif args.command == "clip":
        run_clip(args, pipe)
    elif args.command == "frameloss":
        run_frameloss(args, pipe)
    elif args.command == "soften":
        run_soften(args, pipe)
    else:
        run_batch(args, pipe)


if __name__ == "__main__":
    main()
