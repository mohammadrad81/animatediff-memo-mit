"""Artificial memorization: fine-tune AnimateDiff's UNet (image layers and motion modules; CLIP and the VAE stay frozen)
on a dataset in which some videos are duplicated, so that the model memorizes them, the more copies the more strongly. See section 10 of README.md.

The dataset comes from three sources (video_sources.py); all its videos, captions and links are different:
                 WebVid-10M   OpenVid-1k   UCF-101
  background        23000         800         800     one copy each: they keep the training distribution
  memorized           200          50          50     6 per number of copies (4 + 1 + 1): 2, 3, 4, ..., 51 copies
and a third group that is NOT trained on, the real videos of the FVD reference (quality_eval.py):
  reference          2048         100         100     videos the fine-tuning never sees

Steps (README section 10):
  python finetune.py select                       (once, already done) the random WebVid candidates of the first run
  python finetune.py prepare-openvid --archive dataset_0000.tar     unpack OpenVid-1k, check its videos
  python finetune.py prepare-ucf101 --archive UCF101.rar            unpack UCF-101, check its videos
  python finetune.py select-reference             random WebVid videos for the FVD reference, never trained on
  python webvid.py download --ids-from <reference candidates> --per-caption 0     download them
  python finetune.py choose                       which OpenVid and UCF-101 videos are memorized / background / reference
  python finetune.py caption-ucf101 --shard k/4   captions for the chosen UCF-101 clips (a vision-language model)
  python finetune.py build                        the table: the copies of every video, and the FVD reference
  python finetune.py latents --size 512 --shard k/4   optional: encode every video once with the VAE (train --latents)
  accelerate launch ... finetune.py train         fine-tune the UNet (and log every video's loss: <out>/losses)
  python finetune.py losses --out <run>          figures of that loss log: memorized against background videos
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # the DataLoader workers tokenize the captions
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for reproducible results (see set_seed below)
# Grow the GPU memory blocks instead of reserving new ones: less memory is lost between blocks. At 512x512 a GPU has
# under 0.5 GB to spare, and without it a 1 GB request failed once (PyTorch freed its cache and retried).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import av
import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, DistributedDataParallelKwargs, set_seed
from diffusers import AutoencoderKL, DDPMScheduler
from tqdm import tqdm

from sampler import MODEL_ID, checkpointed_layers, load_pipeline
from video_sources import (PREFIX, SOURCE_NAMES, SOURCES, UCF_TEST_GROUPS, UCF_TYPE_OF, UCF_TYPES, add_source_args,
                           clip_file, openvid_source, source_of, ucf_name, ucf_parts)
from webvid import caption_groups, load_train, normalize, path, square, video_path

# The clips, as AnimateDiff was trained: 16 frames, every 4th frame of the video.
FRAMES = 16
STRIDE = 4


# ------------------------------------------------------------------------------------------------------------------
# Part 1: choosing the samples
# ------------------------------------------------------------------------------------------------------------------

def run_select(args):
    """Draw the candidates at random from ALL of WebVid-10M, and write them in the order they were drawn.

    They must not be chosen among the videos already downloaded: `webvid.py download` starts with the most repeated
    captions, so those videos do not look like the training set. More candidates than needed are drawn because
    some download links are dead and some videos cannot be read (`build` takes the first ones that work)."""
    videos = caption_groups(args)  # videoid, name (the caption), key (normalized caption), group (videos with it)
    videos = videos.merge(load_train(args, ["videoid", "contentUrl"]), on="videoid", how="left")  # the download links
    # Shuffle the videos, THEN keep the first video of each caption. Every video has the same chance, so frequent
    # captions stay more likely than rare ones, as in the training set; each caption is kept only once.
    videos = videos.sample(frac=1, random_state=args.seed).drop_duplicates("key")
    # The same for the links. The memorized samples are taken from these candidates too, so all of them are unique.
    videos = videos.drop_duplicates("contentUrl").head(args.candidates)
    out = path(args, "finetune", "candidates.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    videos = videos.rename(columns={"name": "caption", "group": "caption_count"})
    videos[["videoid", "contentUrl", "caption", "caption_count"]].to_csv(out, index=False)
    print(f"{len(videos)} candidates -> {out}\nnow download them:  python webvid.py download --ids-from {out} --per-caption 0")


def read_clip(file):
    """The clip of a video: 16 frames from its first 61 frames (the same frames every time, so that the copies of a
    video really are the same sample). Shorter videos: 16 frames evenly spaced over the whole video.
    -> uint8 numpy array [frames, H, W, 3]."""
    wanted = (FRAMES - 1) * STRIDE + 1
    frames = []
    with av.open(file) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == wanted:
                break  # the rest of the video is not needed
    if len(frames) < FRAMES:
        raise ValueError(f"{file}: only {len(frames)} frames")
    return np.stack([frames[i] for i in np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)])


def can_read(file):
    """True if the video exists and its clip can be decoded."""
    try:
        read_clip(file)
        return True
    except Exception:  # missing (dead link) or broken file
        return False


FULL_CLIP = (FRAMES - 1) * STRIDE + 1  # 61 frames: a clip of 16 frames, every 4th


def clip_length(file):
    """How many of the 61 frames read_clip wants the video has: 61 = a full clip (every 4th frame); 16-60 = a short video
    (read_clip spreads its 16 frames over the whole video); below 16 = it cannot be used (0: it cannot be read)."""
    n = 0
    try:
        with av.open(file) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                frame.to_ndarray(format="rgb24")
                n += 1
                if n == FULL_CLIP:
                    break
    except Exception:
        return 0
    return n


def duplication_frequencies(n):
    """The first n natural numbers except 1: 2, 3, 4, ..., n + 1. To try another spectrum of copies, change this function."""
    return list(range(2, n+2))


def write_csv(df, file):
    """Written under another name first: a CSV that exists is complete."""
    os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
    df.to_csv(file + ".tmp", index=False)
    os.replace(file + ".tmp", file)


# ------------------------------------------------------------------------------------------------------------------
# Part 1b: the two other sources, OpenVid-1k and UCF-101
# ------------------------------------------------------------------------------------------------------------------

OPENVID_FIELDS = ["caption", "fps", "frame", "seconds", "aesthetic_score", "motion_score", "temporal_consistency_score",
                  "camera_motion", "part_id"]


def run_prepare_openvid(args):
    """Unpack OpenVid-1k (dataset_0000.tar of finetrainers/OpenVid-1k-split, in WebDataset format: <key>.video and one
    small file per field) into <openvid-root>/videos/<key>.mp4, and write <openvid-root>/openvid.csv, one row per video:
    videoid, key, youtube (the YouTube video it was cut from), caption, the archive's other fields, and frames
    (clip_length: 61 = a full clip)."""
    videos = os.path.join(args.openvid_root, "videos")
    os.makedirs(videos, exist_ok=True)
    fields = {}
    with tarfile.open(args.archive) as tar:
        for member in tqdm(tar, desc="unpacking", unit=" files"):
            if not member.isfile():
                continue
            key, _, field = member.name.rpartition(".")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key):  # only plain names: nothing is written outside the folder
                raise SystemExit(f"unexpected file in the archive: {member.name!r}")
            if field == "video":
                target = os.path.join(videos, f"{key}.mp4")
                if not (os.path.exists(target) and os.path.getsize(target) == member.size):
                    with open(target + ".tmp", "wb") as out:
                        shutil.copyfileobj(tar.extractfile(member), out)
                    os.replace(target + ".tmp", target)
            elif field in OPENVID_FIELDS:
                fields.setdefault(key, {})[field] = tar.extractfile(member).read().decode("utf-8").strip()
    table = pd.DataFrame.from_dict(fields, orient="index").rename_axis("key").reset_index().sort_values("key")
    table.insert(0, "videoid", PREFIX["openvid"] + table["key"])
    table.insert(2, "youtube", table["key"].map(openvid_source))
    files = [clip_file(args, v) for v in table["videoid"]]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"{len(missing)} videos have metadata but no video, e.g. {missing[0]}")
    print(f"checking {len(files)} videos")
    with ProcessPoolExecutor(args.workers) as pool:
        table["frames"] = list(pool.map(clip_length, files, chunksize=4))
    write_csv(table, os.path.join(args.openvid_root, "openvid.csv"))
    fps = pd.to_numeric(table["fps"], errors="coerce")
    words = table["caption"].str.split().str.len()
    print(f"{len(table)} videos from {table['youtube'].nunique()} YouTube videos; {(table['frames'] == FULL_CLIP).sum()} full "
          f"clips, {(table['frames'] < FRAMES).sum()} unusable; fps {fps.min():.0f}-{fps.max():.0f} (median {fps.median():.0f}); "
          f"caption words median {words.median():.0f} (max {words.max()})\n-> {os.path.join(args.openvid_root, 'openvid.csv')}")


def unpack_ucf101(archive, root):
    """Unpack UCF101.rar into <root>/UCF-101/<class>/<clip>.avi with the system's libarchive (the 7z of Ubuntu cannot
    read this RAR: its RAR codec is not free software, and it is left out). Only files named UCF-101/<class>/v_*.avi are
    written; clips that are already there with the right size are skipped. libarchive checks every file's checksum."""
    import ctypes
    lib = ctypes.CDLL("libarchive.so.13")
    p, i64 = ctypes.c_void_p, ctypes.c_int64
    for name, restype, argtypes in [
            ("archive_read_new", p, []), ("archive_read_support_format_all", ctypes.c_int, [p]),
            ("archive_read_support_filter_all", ctypes.c_int, [p]), ("archive_read_free", ctypes.c_int, [p]),
            ("archive_read_open_filename", ctypes.c_int, [p, ctypes.c_char_p, ctypes.c_size_t]),
            ("archive_read_next_header", ctypes.c_int, [p, ctypes.POINTER(p)]),
            ("archive_read_data", ctypes.c_ssize_t, [p, p, ctypes.c_size_t]), ("archive_read_data_skip", ctypes.c_int, [p]),
            ("archive_entry_pathname", ctypes.c_char_p, [p]), ("archive_entry_filetype", ctypes.c_uint, [p]),
            ("archive_entry_size", i64, [p]), ("archive_error_string", ctypes.c_char_p, [p])]:
        getattr(lib, name).restype, getattr(lib, name).argtypes = restype, argtypes
    reader = lib.archive_read_new()
    lib.archive_read_support_format_all(reader)
    lib.archive_read_support_filter_all(reader)
    if lib.archive_read_open_filename(reader, archive.encode(), 1 << 20) != 0:
        raise SystemExit(f"{archive}: {lib.archive_error_string(reader)}")
    entry, buffer, written = p(), ctypes.create_string_buffer(1 << 20), 0
    bar = tqdm(desc="unpacking", unit=" clips")
    try:
        while (status := lib.archive_read_next_header(reader, ctypes.byref(entry))) != 1:  # 1: the end of the archive
            if status < -20:  # (-20 is a warning)
                raise SystemExit(f"{archive}: {lib.archive_error_string(reader)}")
            name = lib.archive_entry_pathname(entry).decode()
            if lib.archive_entry_filetype(entry) != 0o100000 or not re.fullmatch(r"UCF-101/[A-Za-z]+/v_[A-Za-z]+_g\d+_c\d+\.avi", name):
                lib.archive_read_data_skip(reader)
                continue
            target = os.path.join(root, name)
            if os.path.exists(target) and os.path.getsize(target) == lib.archive_entry_size(entry):
                lib.archive_read_data_skip(reader)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target + ".tmp", "wb") as out:
                    while (n := lib.archive_read_data(reader, buffer, len(buffer))) > 0:
                        out.write(buffer.raw[:n])
                if n < 0:
                    raise SystemExit(f"{name}: {lib.archive_error_string(reader)}")
                os.replace(target + ".tmp", target)
                written += 1
            bar.update()
    finally:
        lib.archive_read_free(reader)
        bar.close()
    print(f"{written} clips written")


def run_prepare_ucf101(args):
    """Unpack UCF101.rar into <ucf-root>/UCF-101/<class>/<clip>.avi, and write <ucf-root>/ucf101.csv, one row
    per clip: videoid, class (its folder), type (one of the five action types), group (1-25: the clips of a group come
    from one YouTube video), clip, split1 (test for groups 1-7, the test set of the official split 1; train otherwise)
    and frames (clip_length: 61 = a full clip)."""
    unpack_ucf101(args.archive, args.ucf_root)
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(args.ucf_root, "UCF-101", "*", "*.avi")))
    parts = [ucf_parts(n) for n in names]
    table = pd.DataFrame({"videoid": [PREFIX["ucf101"] + n for n in names], "class": [p[0] for p in parts],
                          "type": [UCF_TYPE_OF[p[0]] for p in parts], "group": [p[1] for p in parts], "clip": [p[2] for p in parts]})
    table["split1"] = np.where(table["group"].isin(UCF_TEST_GROUPS), "test", "train")
    if len(table) != 13320 or table["class"].nunique() != 101:
        raise SystemExit(f"{len(table)} clips of {table['class'].nunique()} classes: UCF-101 has 13320 clips of 101 classes")
    print(f"checking {len(table)} clips")
    with ProcessPoolExecutor(args.workers) as pool:
        table["frames"] = list(pool.map(clip_length, [clip_file(args, v) for v in table["videoid"]], chunksize=16))
    write_csv(table, os.path.join(args.ucf_root, "ucf101.csv"))
    print(f"{len(table)} clips, {(table['frames'] == FULL_CLIP).sum()} full, {(table['frames'] < FRAMES).sum()} unusable; "
          f"{table.groupby(['class', 'group']).ngroups} groups (class, group)\n-> {os.path.join(args.ucf_root, 'ucf101.csv')}")


def run_select_reference(args):
    """Random WebVid-10M videos for the FVD reference, drawn as in `select` (every video the same chance, one per
    caption), but never trained on: no video, caption or link of the WebVid fine-tuning table or of `select`'s
    candidates. More than needed, as some links are dead (`build` takes the first ones that can be read)."""
    seen = pd.concat([pd.read_csv(f, keep_default_na=False, usecols=["videoid", "contentUrl", "caption"])
                      for f in [args.webvid_table, path(args, "finetune", "candidates.csv")]])
    videos = caption_groups(args).merge(load_train(args, ["videoid", "contentUrl"]), on="videoid", how="left")
    videos = videos.sample(frac=1, random_state=args.seed).drop_duplicates("key").drop_duplicates("contentUrl")
    videos = videos[~videos["videoid"].astype(str).isin(set(seen["videoid"].astype(str))) &
                    ~videos["key"].isin(set(seen["caption"].map(normalize))) & ~videos["contentUrl"].isin(set(seen["contentUrl"]))]
    videos = videos.head(args.candidates).rename(columns={"name": "caption", "group": "caption_count"})
    out = os.path.join(args.data, "webvid_reference_candidates.csv")
    write_csv(videos[["videoid", "contentUrl", "caption", "caption_count"]], out)
    print(f"{len(videos)} candidates -> {out}\nnow download them:  python webvid.py download --ids-from {out} --per-caption 0")


def choose_openvid(args, rng):
    """OpenVid-1k: the memorized and reference videos are the only clip of their YouTube video, so nothing else comes
    from the same footage. The background takes one clip of every YouTube video that is left, then a second, ...: as few
    clips of one YouTube video as possible (with 1000 videos from 878 YouTube videos, a few share one)."""
    videos = pd.read_csv(os.path.join(args.openvid_root, "openvid.csv"), keep_default_na=False)
    videos = videos[videos["frames"] >= FRAMES]
    videos = videos.iloc[rng.permutation(len(videos))]
    # A caption must point to one video, also as CLIP reads it (its first 77 tokens: OpenVid's captions are long, and
    # some differ only further on). Of the videos that share one, a random one is kept.
    videos = videos[~clip_truncated(videos["caption"]).map(normalize).duplicated()]
    m, b, r = args.openvid_memorized, args.openvid_background, args.openvid_reference
    alone = videos[videos.groupby("youtube")["videoid"].transform("size") == 1]
    rest = videos.drop(alone.index[:m + r])
    rest = rest.assign(turn=rest.groupby("youtube").cumcount()).sort_values("turn", kind="stable")
    if len(alone) < m + r or len(rest) < b:
        raise SystemExit(f"OpenVid-1k: {len(alone)} videos alone in their YouTube video for {m} memorized + {r} reference, "
                         f"{len(rest)} left for {b} background")
    parts = [("memorized", alone.iloc[:m]), ("reference", alone.iloc[m:m + r]), ("background", rest.head(b))]
    out = pd.concat([part.assign(role=role) for role, part in parts])
    return pd.DataFrame({"videoid": out["videoid"], "source": "openvid", "role": out["role"], "caption": out["caption"],
                         "origin": out["youtube"], "ucf_class": "", "ucf_type": ""})


def choose_ucf101(args, rng):
    """UCF-101, with at most one clip of every group (the clips of a group are cut from one YouTube video), only full
    clips (61 frames), the fine-tuning from the training groups 8-25 and the reference from the test groups 1-7 of the
    official split 1:
      memorized   one clip in each of `m` classes, the classes spread over the five action types in proportion to
                  their number of classes (50 -> Sports 25, Human-Object 10, Body-Motion 8, Instruments 5, Human-Human 2)
      background  the same number of clips from every class (800 = 101 x 7 + 93: 93 random classes get 8), each from a
                  group of its own, never the group of a memorized clip
      reference   one clip in each of `r` random classes, from the test groups"""
    clips = pd.read_csv(os.path.join(args.ucf_root, "ucf101.csv"))
    full = clips[clips["frames"] == FULL_CLIP]
    groups_of = lambda c, split: sorted(full.loc[(full["class"] == c) & (full["split1"] == split), "group"].unique())
    classes = sorted(UCF_TYPE_OF)
    m, b, r = args.ucf_memorized, args.ucf_background, args.ucf_reference
    if m > len(classes) or r > len(classes):
        raise SystemExit("UCF-101: at most one memorized and one reference clip per class (101)")

    # The memorized classes: as many per action type as its share of the 101 classes (largest remainders round up).
    share = {t: m * len(c) / len(classes) for t, c in UCF_TYPES.items()}
    count = {t: int(s) for t, s in share.items()}
    for t in sorted(share, key=lambda t: count[t] - share[t])[:m - sum(count.values())]:
        count[t] += 1
    picks, used = [], {}
    for t, members in UCF_TYPES.items():
        for c in rng.choice(sorted(members), count[t], replace=False):
            g = int(rng.choice(groups_of(c, "train")))
            picks.append(("memorized", str(c), g))
            used[str(c)] = {g}
    per_class = dict.fromkeys(classes, b // len(classes))
    for c in rng.choice(classes, b % len(classes), replace=False):
        per_class[str(c)] += 1
    for c in classes:
        free = [g for g in groups_of(c, "train") if g not in used.get(c, set())]
        if len(free) < per_class[c]:
            raise SystemExit(f"UCF-101: {c} has only {len(free)} training groups left for {per_class[c]} background clips")
        picks += [("background", c, int(g)) for g in rng.choice(free, per_class[c], replace=False)]
    for c in sorted(rng.choice(classes, r, replace=False)):
        picks.append(("reference", str(c), int(rng.choice(groups_of(c, "test")))))

    rows = []
    for role, c, g in picks:  # a random full clip of every chosen group
        pool = full[(full["class"] == c) & (full["group"] == g)].sort_values("clip")
        rows.append({"videoid": pool["videoid"].iloc[rng.integers(len(pool))], "source": "ucf101", "role": role,
                     "caption": "", "origin": f"{c}_g{g:02d}", "ucf_class": c, "ucf_type": UCF_TYPE_OF[c]})
    out = pd.DataFrame(rows)
    assert out["origin"].is_unique  # one clip per group
    return out


def run_choose(args):
    """Which OpenVid-1k and UCF-101 videos are memorized, background or FVD reference -> <data>/choice.csv (videoid,
    source, role, caption, origin: the YouTube video or UCF-101 group it comes from, ucf_class, ucf_type). The UCF-101
    captions are empty: `caption-ucf101` writes them."""
    rng = np.random.default_rng(args.seed)
    choice = pd.concat([choose_openvid(args, rng), choose_ucf101(args, rng)], ignore_index=True)
    out = os.path.join(args.data, "choice.csv")
    write_csv(choice, out)
    print(choice.groupby(["source", "role"]).size().unstack().to_string())
    ucf = choice[(choice["source"] == "ucf101") & (choice["role"] == "memorized")]
    print(f"UCF-101 memorized, per action type: {ucf['ucf_type'].value_counts().to_dict()}\n-> {out}")


# The captioning model of UCF-101 (which has only class names), fixed to one version.
CAPTION_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
CAPTION_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"  # the version downloaded on 2026-12-10
CAPTION_PROMPT = ("These are frames of a short video clip of the action \"{action}\". Write a caption for the clip, in the "
                  "style of a stock-footage description: one sentence of 10 to 30 words that says who or what is seen, "
                  "what they are doing, and where. Mention details that are visible in this clip, such as the people, "
                  "their clothes, the objects, the colors and the place. Do not mention the image quality, and do not "
                  "say that it is a video. Answer with the caption only.")


def load_captioner():
    """The vision-language model and its processor, on this process's GPU."""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(CAPTION_MODEL, revision=CAPTION_REVISION,
                                                               dtype=torch.bfloat16, device_map="cuda").eval()
    return model, AutoProcessor.from_pretrained(CAPTION_MODEL, revision=CAPTION_REVISION)


@torch.no_grad()
def describe(model, processor, frames, action, seed=None):
    """One caption of a clip (uint8 [16, H, W, 3], the frames the fine-tuning reads). seed None: the most likely
    caption (greedy); otherwise a sampled one, to replace a caption that another clip already has."""
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": CAPTION_PROMPT.format(action=action)}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    # The 16 frames are every 4th frame of a 25 fps video: 6.25 frames per second.
    # cap_pixels_per_frame=False: the resizing these captions were made with (transformers 5.18; 5.22 changes the default).
    inputs = processor(text=[text], videos=[frames], videos_kwargs={"fps": 25 / STRIDE, "do_sample_frames": False,
                                                                    "cap_pixels_per_frame": False},
                       return_tensors="pt").to(model.device)
    options = dict(do_sample=False) if seed is None else dict(do_sample=True, temperature=0.9, top_p=0.95)
    if seed is not None:
        torch.manual_seed(seed)
    out = model.generate(**inputs, max_new_tokens=80, **options)
    caption = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return " ".join(caption.strip().strip('"').split())


def caption_files(args):
    return sorted(glob.glob(os.path.join(args.data, "ucf101_captions_*.csv")))


def run_caption_ucf101(args):
    """Caption the chosen UCF-101 clips (UCF-101 has only class names) with a vision-language model, from the 16
    frames the fine-tuning reads (read_clip), with the class name as a hint. One process per GPU: --shard k/n takes
    every n-th class. The clips of a class are captioned one after another, and a caption that another clip of the
    class already has is drawn again (sampled), so that every caption points to one video. A stopped run continues
    where it stopped. -> <data>/ucf101_captions_<k>of<n>.csv (videoid, caption, tries)"""
    k, n = (int(x) for x in args.shard.split("/"))
    choice = pd.read_csv(os.path.join(args.data, "choice.csv"), keep_default_na=False)
    clips = choice[choice["source"] == "ucf101"].sort_values("videoid")
    classes = sorted(clips["ucf_class"].unique())[k::n]
    out = os.path.join(args.data, f"ucf101_captions_{k}of{n}.csv")
    rows = pd.read_csv(out, keep_default_na=False).to_dict("records") if os.path.exists(out) else []
    done = {r["videoid"] for r in rows}
    todo = clips[clips["ucf_class"].isin(classes) & ~clips["videoid"].isin(done)]
    print(f"shard {k}/{n}: {len(classes)} classes, {len(todo)} of {clips['ucf_class'].isin(classes).sum()} clips to caption -> {out}")
    if todo.empty:
        return
    model, processor = load_captioner()
    caption_of = {r["videoid"]: r["caption"] for r in rows}
    for c in classes:
        mine = clips[clips["ucf_class"] == c]
        taken = {normalize(caption_of[v]) for v in mine["videoid"] if v in caption_of}
        for videoid in tqdm(mine["videoid"][~mine["videoid"].isin(done)], desc=c, leave=False):
            frames = read_clip(clip_file(args, videoid))
            caption, tries = describe(model, processor, frames, ucf_name(c)), 0
            while normalize(caption) in taken and tries < args.tries:
                tries += 1
                caption = describe(model, processor, frames, ucf_name(c), seed=args.seed * 1000 + tries)
            if normalize(caption) in taken:
                raise SystemExit(f"{videoid}: no caption of its own after {tries} tries ({caption!r})")
            taken.add(normalize(caption))
            rows.append({"videoid": videoid, "caption": caption, "tries": tries})
            write_csv(pd.DataFrame(rows), out)  # after every clip: a stopped run loses nothing
            print(f"{videoid}: {caption}" + (f"  (try {tries + 1})" if tries else ""), flush=True)
    print(f"-> {out}")


def clip_truncated(captions):
    """The captions as the text encoder sees them: CLIP reads at most 77 tokens, so a longer caption is cut."""
    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    ids = tokenizer(list(captions), truncation=True, max_length=tokenizer.model_max_length).input_ids
    return pd.Series(tokenizer.batch_decode(ids, skip_special_tokens=True), index=captions.index)


def run_build(args):
    """Write, in --data:
      finetune.csv           the table the training reads: videoid, source, contentUrl, caption, copies, role
      memorized_prompts.csv  the memorized samples, a sheet for `main.py batch`: index, caption, copies, source
      fvd_reference.csv      the real videos of the FVD reference (quality_eval.py reference), none of them trained on:
                             videoid, source, caption
    WebVid: the rows of --webvid-table (the first fine-tuning) unchanged, so the same videos with the same copies.
    OpenVid-1k and UCF-101: the videos of `choose`, the memorized ones spread over the same numbers of copies."""
    levels = duplication_frequencies(args.levels)
    rng = np.random.default_rng(args.seed)

    webvid = pd.read_csv(args.webvid_table, keep_default_na=False)
    if (webvid["videoid"].astype(str).map(source_of) != "webvid").any():
        raise SystemExit(f"{args.webvid_table}: give the table of the first fine-tuning (WebVid-10M only)")
    webvid["source"] = "webvid"
    choice = pd.read_csv(os.path.join(args.data, "choice.csv"), keep_default_na=False)
    captions = pd.concat([pd.read_csv(f, keep_default_na=False) for f in caption_files(args)]) if caption_files(args) else \
        pd.DataFrame(columns=["videoid", "caption"])
    ucf = choice["source"] == "ucf101"
    choice.loc[ucf, "caption"] = choice.loc[ucf, "videoid"].map(captions.set_index("videoid")["caption"]).fillna("")
    if (choice["caption"] == "").any():
        raise SystemExit(f"{(choice['caption'] == '').sum()} UCF-101 clips have no caption yet: run `caption-ucf101` first")
    choice["contentUrl"] = np.where(  # where the video comes from (it must be unique, as WebVid's links)
        ucf, "UCF101.rar/UCF-101/" + choice["ucf_class"] + "/" + choice["videoid"].str[len(PREFIX["ucf101"]):] + ".avi",
        "OpenVid-1k-split/dataset_0000.tar/" + choice["videoid"].str[len(PREFIX["openvid"]):] + ".video")

    # The copies. Every number of copies gets the same number of videos of each source (default 4 + 1 + 1): WebVid's
    # copies are those of the first fine-tuning; within the other sources, which video gets which number is random.
    parts = [webvid]
    for source in ["openvid", "ucf101"]:
        rows = choice[(choice["source"] == source) & (choice["role"] != "reference")].copy()
        memorized = rows["role"] == "memorized"
        if memorized.sum() % len(levels):
            raise SystemExit(f"{SOURCE_NAMES[source]}: {memorized.sum()} memorized videos for {len(levels)} numbers of copies")
        rows["copies"] = 1
        rows.loc[memorized, "copies"] = rng.permutation(np.repeat(levels, memorized.sum() // len(levels)))
        parts.append(rows)
    table = pd.concat(parts, ignore_index=True)[["videoid", "source", "contentUrl", "caption", "copies", "role"]]
    table["videoid"] = table["videoid"].astype(str)
    memorized = table[table["role"] == "memorized"]
    per_level = memorized.groupby(["copies", "source"]).size().unstack(fill_value=0)
    if sorted(per_level.index) != levels or len(per_level.drop_duplicates()) != 1:
        raise SystemExit(f"the numbers of copies are not spread evenly:\n{per_level}")

    # The FVD reference: the first readable WebVid candidates of `select-reference`, and the reference videos of `choose`.
    candidates = pd.read_csv(os.path.join(args.data, "webvid_reference_candidates.csv"), keep_default_na=False)
    print(f"checking that {len(candidates)} WebVid reference candidates can be read")
    with ProcessPoolExecutor(args.workers) as pool:
        readable = list(pool.map(can_read, [video_path(args, v) for v in candidates["videoid"]], chunksize=16))
    candidates = candidates[readable].head(args.webvid_reference)
    if len(candidates) < args.webvid_reference:
        raise SystemExit(f"only {len(candidates)} WebVid reference videos can be read: run `select-reference` with more "
                         "--candidates (the first ones stay the same), then download again")
    reference = pd.concat([candidates.assign(source="webvid"), choice[choice["role"] == "reference"]], ignore_index=True)
    reference = reference[["videoid", "source", "caption"]].astype({"videoid": str})

    # Every video, caption and link appears only once, also as CLIP reads the caption (77 tokens), and no reference
    # video is trained on, nor one with a caption that is.
    keys = table["caption"].map(normalize)
    for name, values in [("videoid", table["videoid"]), ("contentUrl", table["contentUrl"]), ("caption", keys),
                         ("caption (first 77 tokens)", clip_truncated(table["caption"]).map(normalize))]:
        if not values.is_unique:
            raise SystemExit(f"repeated {name} in the table, e.g. {values[values.duplicated()].iloc[0]!r}")
    if reference["videoid"].isin(table["videoid"]).any() or reference["caption"].map(normalize).isin(keys).any():
        raise SystemExit("a reference video, or its caption, is in the fine-tuning table")

    write_csv(table, os.path.join(args.data, "finetune.csv"))
    write_csv(memorized.rename(columns={"videoid": "index"})[["index", "caption", "copies", "source"]],
              os.path.join(args.data, "memorized_prompts.csv"))
    write_csv(reference, os.path.join(args.data, "fvd_reference.csv"))
    counts = pd.concat([table[["role", "source"]], reference[["source"]].assign(role="reference")]).value_counts()
    print(counts.unstack(fill_value=0).reindex(columns=SOURCES).to_string())
    print(f"{table['copies'].sum()} rows per epoch; copies {levels[0]}..{levels[-1]}, "
          f"{per_level.iloc[0].to_dict()} videos per number of copies")
    print(f"-> {args.data}: finetune.csv, memorized_prompts.csv, fvd_reference.csv")

# ------------------------------------------------------------------------------------------------------------------
# Part 2: the fine-tuning
# ------------------------------------------------------------------------------------------------------------------

def tokenize(tokenizer, caption):
    return tokenizer(caption, padding="max_length", max_length=tokenizer.model_max_length, truncation=True,
                     return_tensors="pt").input_ids[0]


def latent_file(args, videoid):
    """The VAE latents of a video's clip at --size, written by `latents`: float16 [2, 4, frames, size/8, size/8], the
    mean and the standard deviation of the VAE's latent distribution (unscaled), so that training can still draw a new
    sample from it every time, as the VAE does."""
    return os.path.join(args.data, f"latents_{args.size}", f"{videoid}.npy")


def run_latents(args):
    """Encode the clip of every video of the table once with the VAE, so that `train --latents` does not decode the
    videos and run the VAE for every copy again (a 51-copy video is encoded 51 times per epoch otherwise).
    Exactly what training computes: the same clip and crop (read_clip, square), the VAE in float32 under float16
    autocast as in mixed precision. It continues where it stopped; --shard K/N splits the videos over N GPUs."""
    table = pd.read_csv(args.table, keep_default_na=False, dtype={"videoid": str})
    k, n = map(int, args.shard.split("/"))
    videoids = [v for i, v in enumerate(sorted(set(table["videoid"]))) if i % n == k]
    todo = [v for v in videoids if not os.path.exists(latent_file(args, v))]
    print(f"{len(videoids)} videos in shard {k}/{n}, {len(videoids) - len(todo)} already encoded, {len(todo)} to do")
    if not todo:
        return
    os.makedirs(os.path.dirname(latent_file(args, todo[0])), exist_ok=True)

    # Only the VAE (the one load_pipeline uses), in float32 as in training.
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.float32).to("cuda").eval()
    loader = torch.utils.data.DataLoader(ClipDataset(args, todo), batch_size=None, num_workers=args.workers)
    for videoid, video in tqdm(loader, total=len(todo)):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            dist = vae.encode(video.cuda()).latent_dist  # the 16 frames as a batch: [frames, 3, size, size]
        moments = torch.stack([dist.mean, dist.std]).transpose(1, 2)  # [2, frames, 4, h, w] -> [2, 4, frames, h, w]
        file = latent_file(args, videoid)
        with open(file + ".tmp", "wb") as f:  # written whole, then renamed: a stopped run leaves no broken file
            np.save(f, moments.half().cpu().numpy())
        os.replace(file + ".tmp", file)


class ClipDataset(torch.utils.data.Dataset):
    """(videoid, clip in [-1, 1] as [frames, 3, size, size]) for `latents`: the decoding runs in the DataLoader workers."""

    def __init__(self, args, videoids):
        self.args, self.videoids = args, videoids

    def __len__(self):
        return len(self.videoids)

    def __getitem__(self, i):
        clip = read_clip(clip_file(self.args, self.videoids[i]))
        return self.videoids[i], square(clip, self.args.size, crop=True) * 2 - 1


class FineTuneDataset(torch.utils.data.Dataset):
    """The dataset of the fine-tuning. A sample is (video in [-1, 1] as [3, frames, size, size], token ids), or with
    --latents (the VAE latents of `latent_file`, token ids).
    Nothing here is random, so the number of decoding workers cannot change the result."""

    def __init__(self, args, tokenizer):
        self.args, self.tokenizer = args, tokenizer
        table = pd.read_csv(args.table, keep_default_na=False, dtype={"videoid": str})
        # THE DUPLICATION: a row with copies = k is repeated k times, so an epoch shows that video k times.
        table = table.loc[table.index.repeat(table["copies"])]
        self.videoids = table["videoid"].tolist()
        self.captions = table["caption"].tolist()
        self.roles, self.copies = table["role"].tolist(), table["copies"].tolist()  # for the loss log

    def __len__(self):
        return len(self.videoids)

    def __getitem__(self, i):
        """(video or latents, token ids, i: the row, which the loss log turns into the video, its role and copies)."""
        if self.args.latents:
            return (torch.from_numpy(np.load(latent_file(self.args, self.videoids[i]))),
                    tokenize(self.tokenizer, self.captions[i]), i)
        # Center crop and resize; the [0, 1] pixels become [-1, 1], which is what the VAE takes.
        clip = read_clip(clip_file(self.args, self.videoids[i]))
        video = square(clip, self.args.size, crop=True).permute(1, 0, 2, 3) * 2 - 1  # [3, frames, size, size]
        return video, tokenize(self.tokenizer, self.captions[i]), i


class AnimateDiffForTraining(torch.nn.Module):
    """The three networks of AnimateDiff as one module, so that they move to the GPU together. Only the UNet trains.
    forward() returns the diffusion loss of a batch, and for the loss log the loss of every video of the batch and its
    timestep. use_vae=False (train --latents): the batches are precomputed
    latents, and the VAE stays out of the module, so it does not take GPU memory."""

    def __init__(self, pipe, use_vae=True):
        super().__init__()
        self.unet, self.text_encoder = pipe.unet, pipe.text_encoder
        self.vae = pipe.vae if use_vae else None
        self.scaling_factor = pipe.vae.config.scaling_factor
        # The noise schedule AnimateDiff was trained with (and that sampler.py generates with).
        self.noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler", beta_schedule="linear",
                                                             clip_sample=False)

    def forward(self, video, tokens):
        # 1. Video -> latents, frame by frame, and caption -> text embeddings, one copy per frame as the UNet expects.
        #    The VAE and CLIP are frozen, so no gradient is needed here.
        with torch.no_grad():
            if self.vae is None:  # precomputed: [batch, 2, 4, frames, h, w], the mean and std of the VAE's distribution
                mean, std = video.float().unbind(1)
                latents = (mean + std * torch.randn_like(mean)) * self.scaling_factor  # what latent_dist.sample() does
                batch, _, frames = latents.shape[:3]
            else:
                batch, _, frames = video.shape[:3]
                pixels = video.transpose(1, 2).flatten(0, 1)  # [batch * frames, 3, size, size]
                latents = self.vae.encode(pixels).latent_dist.sample() * self.scaling_factor
                latents = latents.unflatten(0, (batch, frames)).transpose(1, 2)  # [batch, 4, frames, h, w]
            text = self.text_encoder(tokens)[0].repeat_interleave(frames, dim=0)

        # 2. Add noise, at a random timestep per video.
        noise = torch.randn_like(latents)
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (batch,), device=latents.device)
        noisy = self.noise_scheduler.add_noise(latents, noise, t)

        # 3. The diffusion loss: the UNet (image layers and motion modules) predicts the noise.
        #    Every layer of the UNet is recomputed in the backward pass instead of keeping its activations in memory
        #    (diffusers' enable_gradient_checkpointing leaves out the motion modules, and that needs far more memory;
        #    recomputing whole blocks instead of single layers does not fit at 512x512).
        with checkpointed_layers(self.unet):
            prediction = self.unet(noisy, t, encoder_hidden_states=text).sample
        loss = F.mse_loss(prediction.float(), noise.float())  # computed as before the loss log, so training is unchanged
        with torch.no_grad():  # the same loss per video (their mean is `loss`), only to be logged
            per_video = (prediction.float() - noise.float()).pow(2).flatten(1).mean(1)
        return loss, per_video, t


def latest_checkpoint(out):
    """The epoch of the last complete checkpoint in the folder, or None. training_state.pt is the last file a checkpoint
    writes, so a checkpoint that was cut off while saving does not count."""
    files = glob.glob(os.path.join(out, "epoch_*", "training_state.pt"))
    return max((int(os.path.basename(os.path.dirname(f)).split("_")[1]) for f in files), default=None)


LOSS_COLUMNS = ["epoch", "step", "gpu", "videoid", "role", "copies", "timestep", "null_prompt", "loss"]


class LossLog:
    """Rows of the loss log, written as they come (line-buffered: a run that stops keeps what it logged)."""

    def __init__(self, file):
        self.file, self.writer = file, csv.writer(file)

    def writerow(self, row):
        self.writer.writerow(row)


def open_loss_log(args, gpu, resumed_epoch):
    """<out>/losses/gpu_<k>.csv, one file per GPU (no communication between them): one row per training video of a batch,
    LOSS_COLUMNS: the epoch, the batch number (`step`, counted over the run), the video, its role and copies, the
    diffusion timestep, whether it was trained on the empty prompt, and its loss (the MSE of the predicted noise, the
    same loss that trains; the batch's loss is the mean of its videos'). Read them with `finetune.py losses`.
    resumed_epoch: --resume from that epoch's checkpoint: the rows of later epochs (of a run cut off in the middle of an
    epoch) are dropped, as they are trained again; None: a new run, a new file."""
    folder = os.path.join(args.out, "losses")
    os.makedirs(folder, exist_ok=True)
    path_ = os.path.join(folder, f"gpu_{gpu}.csv")
    if resumed_epoch is not None and os.path.exists(path_):
        kept = pd.read_csv(path_, keep_default_na=False, dtype={"videoid": str})
        kept[kept["epoch"] <= resumed_epoch].to_csv(path_, index=False)
        file = open(path_, "a", newline="", buffering=1)
    else:  # a new run (or a run from before the loss log existed: its earlier epochs have no losses)
        file = open(path_, "w", newline="", buffering=1)
        csv.writer(file).writerow(LOSS_COLUMNS)
    return LossLog(file)


def run_losses(args):
    """Figures of the loss log of a run (<out>/losses/gpu_*.csv, written by `train`), in <out>/losses:
      losses_per_epoch     the mean loss per epoch of the memorized and the background videos, raw (left) and relative
                           (right): each video's loss divided by the mean loss of all videos at the same timesteps in
                           that epoch (bins of --timestep-bin), as the timestep decides most of a loss. 1 = average;
                           memorized below background = the model fits the duplicated videos better than the others.
      losses_by_copies     the relative loss of the last epoch per group of copies (background first)
      losses_by_timestep   the mean loss per timestep bin in the last epoch, memorized and background
    Rows trained on the empty prompt are left out (the caption plays no part in them). The intervals are t-intervals
    over the logged videos (--confidence). -> also losses_summary.csv (per epoch and role)."""
    from scipy.stats import t as student
    from memorization_eval import BACKGROUND_COLOR, GRID, INK, MEMORIZED_COLOR, MUTED, pyplot, save_figures
    files = sorted(glob.glob(os.path.join(args.out, "losses", "gpu_*.csv")))
    if not files:
        raise SystemExit(f"no loss log in {args.out}/losses: only runs trained since the loss log existed have one")
    log = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"videoid": str}) for f in files], ignore_index=True)
    total = len(log)
    log = log[log["null_prompt"] == 0].copy()
    print(f"{total} logged videos from {len(files)} GPU(s), {total - len(log)} on the empty prompt left out; "
          f"epochs {log['epoch'].min()}-{log['epoch'].max()}")
    log["bin"] = log["timestep"] // args.timestep_bin
    log["relative"] = log["loss"] / log.groupby(["epoch", "bin"])["loss"].transform("mean")

    def interval(values):
        n = len(values)
        half = student.ppf((1 + args.confidence) / 2, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        return values.mean(), half, n

    summary = pd.DataFrame([{"epoch": e, "role": role, "n": interval(g["loss"])[2],
                             **{f"{c}_{k}": v for c in ("loss", "relative")
                                for k, v in zip(("mean", "ci_half"), interval(g[c])[:2])}}
                            for (e, role), g in log.groupby(["epoch", "role"])])
    plt = pyplot()
    colors = {"memorized": MEMORIZED_COLOR, "background": BACKGROUND_COLOR}
    note = (f"Bars: {args.confidence:.0%} t-interval over the logged videos. Videos trained on the empty prompt are "
            "left out.")

    def style(ax):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    figures = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, column, label in [(axes[0], "loss", "Mean loss (MSE of the noise)"),
                              (axes[1], "relative", "Relative loss (1 = mean at the same timesteps)")]:
        for k, role in enumerate(["background", "memorized"]):
            part = summary[summary["role"] == role]
            ax.errorbar(part["epoch"] + (k - 0.5) * 0.08, part[f"{column}_mean"], yerr=part[f"{column}_ci_half"],
                        fmt="o-", color=colors[role], linewidth=2, markersize=7, capsize=3, markeredgecolor="white",
                        label=("Duplicated" if role == "memorized" else "Background") + " videos")
        if column == "relative":
            ax.axhline(1, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_xticks(sorted(log["epoch"].unique()))
        style(ax)
    axes[0].set_title("Training loss per epoch", loc="left", color=INK)
    axes[1].set_title("Loss relative to the same timesteps", loc="left", color=INK)
    axes[0].legend(frameon=False)
    fig.text(0.01, 0.005, note, fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    figures["losses_per_epoch"] = fig

    last = log[log["epoch"] == log["epoch"].max()]
    levels = np.array_split(np.sort(last.loc[last["role"] == "memorized", "copies"].unique()), args.bins)
    groups = [("Background\n(1 copy)", last["role"] == "background")] + \
             [(f"{l[0]}–{l[-1]}" if len(l) > 1 else f"{l[0]}", (last["role"] == "memorized") & last["copies"].isin(l)) for l in levels if len(l)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for x, (name, members) in enumerate(groups):
        mean, half, n = interval(last.loc[members, "relative"])
        ax.errorbar([x], [mean], yerr=[half], fmt="o", color=BACKGROUND_COLOR if x == 0 else MEMORIZED_COLOR,
                    markersize=8, capsize=4, markeredgecolor="white")
        ax.annotate(f"n = {n}", (x, mean), textcoords="offset points", xytext=(8, 0), va="center", fontsize=9, color=MUTED)
    ax.axhline(1, color=MUTED, linestyle="--", linewidth=1)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlabel("Copies in the training table")
    ax.set_ylabel("Relative loss (1 = mean at the same timesteps)")
    ax.set_title(f"Relative loss by copies, epoch {last['epoch'].max()}", loc="left", color=INK)
    style(ax)
    fig.text(0.01, 0.005, note, fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    figures["losses_by_copies"] = fig

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for role in ["background", "memorized"]:
        part = last[last["role"] == role].groupby("bin")["loss"]
        centers = (part.mean().index + 0.5) * args.timestep_bin
        ax.plot(centers, part.mean(), "o-", color=colors[role], linewidth=2, markersize=6, label=("Duplicated" if role == "memorized" else "Background") + " videos")
    ax.set_yscale("log")
    ax.set_xlabel("Diffusion timestep (0 = clean, 999 = pure noise)")
    ax.set_ylabel("Mean loss (log scale)")
    ax.set_title(f"Loss by timestep, epoch {last['epoch'].max()}", loc="left", color=INK)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    figures["losses_by_timestep"] = fig

    folder = os.path.join(args.out, "losses")
    summary.to_csv(os.path.join(folder, "losses_summary.csv"), index=False, float_format="%.5g")
    with pd.option_context("display.width", 200):
        print(summary.round(5).to_string(index=False))
    save_figures(figures, folder, None, plt)


def run_train(args):
    """Fine-tune AnimateDiff's whole UNet (image layers and motion modules). The text encoder and the VAE stay frozen."""
    # One process per GPU; float16 where it is safe, for memory. gradient_as_bucket_view: on several GPUs, without it
    # PyTorch keeps a second copy of all the gradients for synchronizing them (6 GB).
    # data_seed: the order of the rows in each epoch depends only on --seed and the epoch number.
    # gradient_accumulation_steps: one weight update every --grad-accum batches (their gradients are summed first), so
    # that an update still sees batch-size x GPUs x grad-accum videos when fewer fit on a GPU (512x512: one).
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=args.grad_accum,
                              dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=args.seed),
                              kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=True)])
    # REPRODUCIBILITY: the same --seed gives the same weights. device_specific: every GPU draws different noise (from
    # seed + its number). deterministic: the GPU only uses algorithms that give the same result every time.
    set_seed(args.seed, device_specific=True, deterministic=True)
    torch.backends.cudnn.deterministic = True

    # Continue from the latest checkpoint of --out, or start a new run in a folder without checkpoints.
    # A new run in a used folder is refused: it would overwrite them, and --resume could later pick up the old ones.
    last_epoch = latest_checkpoint(args.out)
    if args.resume:
        if args.model:
            raise SystemExit("--resume continues from the checkpoints of --out: do not give --model too")
        if last_epoch is None:
            raise SystemExit(f"--resume: no complete checkpoint in {args.out}")
        if last_epoch >= args.epochs:
            raise SystemExit(f"{args.out} has already reached epoch {last_epoch}: to train further, raise --epochs")
        # A different setting would not continue the same training (and other GPUs have no saved random states).
        with open(os.path.join(args.out, "settings.json")) as file:
            saved = json.load(file)
        current = {**vars(args), "gpus": accelerator.num_processes}
        before = {"grad_accum": 1, "latents": False}  # runs made before these options existed
        for key in ["batch_size", "grad_accum", "lr", "size", "null_prompt", "seed", "gpus", "latents"]:
            if saved.get(key, before.get(key)) != current[key]:
                raise SystemExit(f"--resume: {key} is {current[key]}, but this run used {saved[key]}")
        args.table = os.path.join(args.out, "finetune.csv")  # the table of this run, even if `build` ran again since
        accelerator.print(f"continuing from {args.out}/epoch_{last_epoch}")
    elif last_epoch is not None:
        raise SystemExit(f"{args.out} already has checkpoints: use --resume to continue them, or another --out")

    # float32 weights: mixed precision needs them to update the weights accurately.
    start = os.path.join(args.out, f"epoch_{last_epoch}") if args.resume else args.model
    pipe = load_pipeline(device="cpu", dtype=torch.float32, model=start)
    pipe.register_modules(motion_adapter=None)  # already merged into the UNet: only a stale copy would be saved
    # WHAT TRAINS: the whole UNet (normal AnimateDiff training only trains its motion modules). CLIP and the VAE stay
    # frozen, as they did when Stable Diffusion and AnimateDiff were trained.
    pipe.unet.requires_grad_(True).train()
    for network in [pipe.text_encoder, pipe.vae]:
        network.requires_grad_(False).eval()

    if args.latents:  # every video of the table must have been encoded at this size by `latents`
        videoids = set(pd.read_csv(args.table, keep_default_na=False, dtype={"videoid": str})["videoid"])
        missing = [v for v in videoids if not os.path.exists(latent_file(args, v))]
        if missing:
            raise SystemExit(f"--latents: {len(missing)} of the {len(videoids)} videos have no latents in "
                             f"{os.path.dirname(latent_file(args, missing[0]))}: run `finetune.py latents --size {args.size}`")
    model = AnimateDiffForTraining(pipe, use_vae=not args.latents)
    # AdamW with 8-bit statistics. Normal AdamW keeps two extra copies of the 1.3 billion UNet parameters (10 GB): with
    # the weights and the gradients, that alone would nearly fill a 24 GB GPU.
    optimizer = bnb.optim.AdamW8bit(pipe.unet.parameters(), lr=args.lr)
    dataset = FineTuneDataset(args, pipe.tokenizer)
    # shuffle: an epoch goes through all the rows (so all the copies) in random order.
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=args.workers, persistent_workers=args.workers > 0)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    accelerator.print(f"{len(dataset)} rows, {len(loader)} steps per epoch on {accelerator.num_processes} GPU(s) "
                      f"({args.batch_size * accelerator.num_processes * args.grad_accum} videos per weight update), "
                      f"{sum(p.numel() for p in optimizer.param_groups[0]['params']) / 1e6:.0f} M trained parameters")
    empty_prompt = tokenize(pipe.tokenizer, "").to(accelerator.device)

    # Keep what is needed to repeat this run: all its settings, the number of GPUs (it changes the result too) and the
    # table (running `build` again later can give another one, as more links die).
    if accelerator.is_main_process:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "settings.json"), "w") as file:
            json.dump({**vars(args), "gpus": accelerator.num_processes}, file, indent=2)
        if not args.resume:
            shutil.copy(args.table, os.path.join(args.out, "finetune.csv"))

    def save(name):
        """A complete pipeline: load it again with `main.py --model <folder>` or `finetune.py train --model <folder>`."""
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            pipe.save_pretrained(os.path.join(args.out, name))
            print(f"saved {os.path.join(args.out, name)}", flush=True)
        accelerator.wait_for_everyone()

    def save_checkpoint(epoch):
        """The model, plus what --resume needs to carry on exactly where this epoch ended."""
        save(f"epoch_{epoch}")
        folder = os.path.join(args.out, f"epoch_{epoch}")
        # Every GPU has its own random numbers.
        torch.save({"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state()}, os.path.join(folder, f"rng_{accelerator.process_index}.pt"))
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:  # the optimizer is the same on all the GPUs
            state = {"optimizer": optimizer.state_dict(), "scaler": accelerator.scaler.state_dict(), "step": step}
            torch.save(state, os.path.join(folder, "training_state.tmp"))
            # Only now the checkpoint counts as complete (see latest_checkpoint).
            os.replace(os.path.join(folder, "training_state.tmp"), os.path.join(folder, "training_state.pt"))
        accelerator.wait_for_everyone()

    step, first_epoch = 0, 1
    if args.resume:
        folder = os.path.join(args.out, f"epoch_{last_epoch}")
        state = torch.load(os.path.join(folder, "training_state.pt"), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])  # Adam's statistics
        accelerator.scaler.load_state_dict(state["scaler"])  # the scale of the mixed precision
        step, first_epoch = state["step"], last_epoch + 1
        del state
        loader.set_epoch(last_epoch)  # the order of the rows depends on the epoch number
        rng = torch.load(os.path.join(folder, f"rng_{accelerator.process_index}.pt"), weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"])
    losses = open_loss_log(args, accelerator.process_index, last_epoch if args.resume else None)

    for epoch in range(first_epoch, args.epochs + 1):
        bar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", disable=not accelerator.is_main_process)
        for video, tokens, rows in bar:
            # Sometimes train on the empty prompt, as AnimateDiff did: classifier-free guidance needs it.
            null = torch.rand(len(tokens), device=tokens.device) < args.null_prompt
            tokens[null] = empty_prompt
            # With --grad-accum k, accumulate() skips the synchronization of the GPUs and optimizer.step() /
            # zero_grad() do nothing for k - 1 batches; backward() divides the loss by k, so the update uses the mean
            # gradient of the k batches. The last update of an epoch may have fewer batches (accelerate updates at the
            # end of the data). With k = 1 this is the same training as before the option existed.
            with accelerator.accumulate(model):
                loss, per_video, timesteps = model(video, tokens)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)  # as in AnimateDiff's training
                optimizer.step()
                optimizer.zero_grad()
            step += 1  # batches, not weight updates
            bar.set_postfix(loss=f"{loss.item():.4f}")
            for r, value, timestep, empty in zip(rows.tolist(), per_video.tolist(), timesteps.tolist(), null.tolist()):
                losses.writerow([epoch, step, accelerator.process_index, dataset.videoids[r], dataset.roles[r],
                                 dataset.copies[r], timestep, int(empty), f"{value:.6g}"])
            if step == args.max_steps:
                break
        if step == args.max_steps:  # (a short test run)
            break
        if epoch % args.save_every == 0:
            save_checkpoint(epoch)  # memorization can be measured after each of them, and --resume continues from the last
    losses.file.close()
    save("final")
    accelerator.print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Artificial memorization: fine-tune AnimateDiff on a dataset with duplicated videos")
    parser.add_argument("--root", default="data/webvid", help="the WebVid folder of webvid.py (metadata and videos)")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("select", help="draw random candidates from all of WebVid-10M, for `webvid.py download`")
    s.add_argument("--candidates", type=int, default=25000,
                   help="videos to draw: more than --background + --memorized of `build`, as some links are dead")
    s.add_argument("--seed", type=int, default=0)

    parser.add_argument("--data", default="data/finetune_v2",
                        help="folder of the tables of `select-reference`, `choose`, `caption-ucf101` and `build`")
    add_source_args(parser)

    o = sub.add_parser("prepare-openvid", help="unpack OpenVid-1k (dataset_0000.tar) and check its videos")
    o.add_argument("--archive", required=True, help="dataset_0000.tar of finetrainers/OpenVid-1k-split")
    o.add_argument("--workers", type=int, default=16, help="processes checking the videos")

    u = sub.add_parser("prepare-ucf101", help="unpack UCF-101 (UCF101.rar) and check its clips")
    u.add_argument("--archive", required=True, help="UCF101.rar of https://www.crcv.ucf.edu/data/UCF101.php")
    u.add_argument("--workers", type=int, default=16, help="processes checking the clips")

    r = sub.add_parser("select-reference", help="random WebVid-10M videos for the FVD reference, never trained on")
    r.add_argument("--webvid-table", default="outputs/finetune/finetune.csv", help="the table of the first fine-tuning")
    r.add_argument("--candidates", type=int, default=2300, help="videos to draw: more than --webvid-reference of `build`")
    r.add_argument("--seed", type=int, default=1)

    c = sub.add_parser("choose", help="which OpenVid-1k and UCF-101 videos are memorized, background or reference")
    for source, name in [("openvid", "OpenVid-1k"), ("ucf", "UCF-101")]:
        c.add_argument(f"--{source}-memorized", type=int, default=50, help=f"{name} videos to memorize")
        c.add_argument(f"--{source}-background", type=int, default=800, help=f"{name} videos with one copy")
        c.add_argument(f"--{source}-reference", type=int, default=100, help=f"{name} videos of the FVD reference")
    c.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("caption-ucf101", help="caption the chosen UCF-101 clips with a vision-language model")
    p.add_argument("--shard", default="0/1", help="K/N: this process captions every N-th class from class K (one per GPU)")
    p.add_argument("--tries", type=int, default=10, help="sampled captions tried when a caption repeats one of its class")
    p.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("build", help="the table of the fine-tuning (copies of every video) and the FVD reference")
    b.add_argument("--webvid-table", default="outputs/finetune/finetune.csv",
                   help="the table of the first fine-tuning: its WebVid rows are kept as they are")
    b.add_argument("--levels", type=int, default=50, help="numbers of copies: 2, 3, ..., levels + 1")
    b.add_argument("--webvid-reference", type=int, default=2048, help="WebVid videos of the FVD reference")
    b.add_argument("--seed", type=int, default=0, help="which OpenVid-1k / UCF-101 video gets which number of copies")
    b.add_argument("--workers", type=int, default=16, help="processes checking the videos")

    t = sub.add_parser("train", help="fine-tune the UNet (run it with `accelerate launch` for several GPUs)")
    t.add_argument("--table", default="data/finetune_v2/finetune.csv", help="the table written by `build`")
    t.add_argument("--out", default="outputs/finetune_v2", help="folder for the fine-tuned models")
    t.add_argument("--model", default=None, help="start a new training from a saved model (default: the original AnimateDiff)")
    t.add_argument("--resume", action="store_true", help="continue the run in --out from its latest checkpoint")
    t.add_argument("--epochs", type=int, default=15, help="total epochs of the run, also with --resume")
    t.add_argument("--save-every", type=int, default=1, help="save a checkpoint every this many epochs")
    t.add_argument("--max-steps", type=int, default=None, help="stop after this many batches (for a short test run)")
    t.add_argument("--batch-size", type=int, default=2, help="videos per GPU (256x256: 3 does not fit in 24 GB; 512x512: 1)")
    t.add_argument("--grad-accum", type=int, default=1,
                   help="batches whose gradients are summed for one weight update (512x512: 2, to keep 8 videos per update)")
    t.add_argument("--latents", action="store_true", help="train on the latents of `latents` (same --size) instead of the videos")
    t.add_argument("--lr", type=float, default=1e-5, help="learning rate of the UNet")
    t.add_argument("--size", type=int, default=256, help="videos are center-cropped and resized to this (AnimateDiff: 256)")
    t.add_argument("--null-prompt", type=float, default=0.1, help="share of the samples trained on the empty prompt")
    t.add_argument("--workers", type=int, default=8, help="processes decoding the videos, per GPU")
    t.add_argument("--seed", type=int, default=0, help="the same seed, GPUs and settings give the same weights")

    ls = sub.add_parser("losses", help="figures of the loss log of a run (<out>/losses), memorized against background")
    ls.add_argument("--out", required=True, help="the --out of the training run, e.g. outputs/finetune_v3")
    ls.add_argument("--timestep-bin", type=int, default=100, help="width of the timestep bins of the relative loss")
    ls.add_argument("--bins", type=int, default=5, help="groups of copies in losses_by_copies")
    ls.add_argument("--confidence", type=float, default=0.95, help="level of the intervals")

    lt = sub.add_parser("latents", help="encode every video of the table once with the VAE, for `train --latents`")
    lt.add_argument("--table", default="data/finetune_v2/finetune.csv", help="the table written by `build`")
    lt.add_argument("--size", type=int, default=256, help="the --size of the training")
    lt.add_argument("--shard", default="0/1", help="K/N: this process encodes every N-th video from video K (one per GPU)")
    lt.add_argument("--workers", type=int, default=8, help="processes decoding the videos")

    args = parser.parse_args()
    {"select": run_select, "prepare-openvid": run_prepare_openvid, "prepare-ucf101": run_prepare_ucf101,
     "select-reference": run_select_reference, "choose": run_choose, "caption-ucf101": run_caption_ucf101,
     "build": run_build, "latents": run_latents, "train": run_train, "losses": run_losses}[args.command](args)


if __name__ == "__main__":
    main()
