# =============================================================================
# TRAIN WINDOWS  -  step 3 for T6, one self-contained script
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator GPU (T4 x2 or P100),  Internet ON
#   + Add Input -> the competition
#   + Add Input -> Your Work -> labels_llm              (the labels)
#   + Add Input -> Your Work -> every preprocess_images notebook: the primary and the
#     secondary series, all planes (v9 splits them: e.g. sagittal + coronal in one
#     notebook, axial in another). The script finds and joins them, and refuses
#     caches that were prepared differently.
# Internet is needed ONCE, to download the pretrained ConvNeXt weights.
# Runtime: estimated 10 to 15 minutes per epoch on a T4 (the first epoch's
# time is the real number). It stops by itself before TIME_BUDGET_MIN.
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES, AND WHY IT IS A NEW SCRIPT
#
# T1 to T5 (train_image_model.py) showed every slice to the network on its own
# and pooled 72 slices with one shared attention. Other teams measured a
# different design at 0.91 to 0.92 on the same 58 studies (guide 15.6), and
# our single changes around the old design stayed inside the noise. T6 is our
# own version of that design, written from scratch:
#
#   a WINDOW = three neighbouring slices stacked as the three colour channels,
#       so the 2-D network sees a little depth
#   0.42 mm per pixel (336 px on 140 mm), both series per plane: 6 slots
#   each finding has its OWN attention over the windows (WindowNet)
#   each training step shows a study as WINDOWS_PER_STUDY random windows,
#       different every epoch; validation and the submission use them all
#   ConvNeXt-Tiny, pretrained on ImageNet-22k
#
# FIVE FOLDS. The report-labelled studies are split into N_FOLDS parts. Fold k
# trains on the other parts and is measured on part k (about 870 studies
# instead of 434), so every study is held out exactly once. Each fold's model
# is saved as knee_model_fold<k>.pt, and make_submission averages them. Each
# fold also saves its held-out predictions (oof_fold<k>.csv) and its
# predictions on the 58 (real_fold<k>.csv), so models can be compared study
# by study afterwards instead of by one noisy number.
#
# The 58 expert-labelled studies are never trained on and never choose
# anything: every fold picks its best epoch on its own held-out fold.
#
# SELF-TEACHING (v5, TEACHER_WEIGHT > 0). T6's five folds already predicted
# every report-labelled study while it was held out (oof_fold<k>.csv), and
# those predictions are better than the report labels they learned from (REAL
# AUC 0.90 against the labels' 0.84 on the 58). With TEACHER_WEIGHT = w each
# study's training target becomes (1 - w) x its report label + w x T6's
# held-out prediction for it. The teacher can repair what reports leave out:
# Fracture is in 31% of expert labels but 7% of reports.
#   + Add Input -> Your Work -> T6's datasets (fold 0 and folds 1-4), and no
#     other run's oof_fold<k>.csv: the script stops rather than guess.
# The derived AUC printed during training is FLATTERED when a teacher is used:
# the teacher for a training study was trained on the other folds, including
# this fold's held-out studies and their labels. Judge a taught model on the
# 58 (REAL AUC) and the leaderboard, never on its derived AUC.
#
# GRADED LABELS (v13, GRADED = True, model G1). labels_llm v7/v8 (Qwen3-14B)
# writes labels_llm2.csv, which says HOW MUCH of each finding a report
# describes: present_major or present_minor. With GRADED = True an asserted
# finding is trained towards 0.95 when major, 0.85 when minor and 0.90 when no
# size was given, so a small effusion ranks below a large one. Validation keeps
# the plain yes/no labels. G1 is trained WITHOUT a teacher on purpose: it exists
# to make DIFFERENT mistakes from T9, and a model taught by T9 copies T9.
#   LABELS_FILE = "labels_llm2.csv", GRADED = True, TEACHER_WEIGHT = 0.0
#   + Add Input -> Your Work -> the labels_llm v8 version that finished all 4,407
#     (instead of labels_llm). The script stops if the file is incomplete, because
#     a missing study would change the fold split and break the comparison with T9.
# =============================================================================
#
# PIPELINE for T6:
#
#   1  labels_llm.py            GPU  Internet ON    reports        -> labels_llm.csv
#   2  preprocess_images.py v7  CPU  Internet OFF   DICOMs         -> cache (primary)
#      preprocess_images.py v7  CPU  Internet OFF   DICOMs         -> cache2 (secondary)
#   3  train_windows.py         GPU  Internet ON    labels + both  -> knee_model_fold<k>.pt
#   4  make_submission.py v10   GPU  Internet OFF   models + test  -> submission.csv

# =============================================================================
# SETTINGS - the only lines you should normally change
# =============================================================================
SCRIPT_VERSION = "train_windows.py  v13  (2026-10-06)"

LABELS_FILE = "labels_llm.csv"
BACKBONE = "convnext_tiny"
FOLDS = (0,)              # which folds THIS run trains. TRIAL: fold 0 alone, then (1, 2, 3, 4)
N_FOLDS = 5
SECOND_SERIES = True      # both series per plane (6 slots); False = the primary cache only
EPOCHS = 8
WINDOWS_PER_STUDY = 12    # random windows per study per training step (all of them at validation)
BATCH = 8                 # studies per optimiser step
MICRO_BATCH = 2           # studies per GPU pass: 2 x 12 windows, about 3.7 GB (measured ~153 MB/window)
LR = 1e-3                 # learning rate of the new layers on top
BACKBONE_LR = 1e-4        # the pretrained backbone moves 10x more gently
WEIGHT_DECAY = 0.02
PRETRAINED = True         # start from ImageNet-22k weights (needs Internet ON)
CANONICALISE_LATERALITY = False   # T6 does not mirror left knees (the design it follows did not)
TIME_BUDGET_MIN = 480     # stop before this many minutes (GPU sessions allow 540)
SEED = 42                 # fixes the fold split and the random choices
TEACHER_WEIGHT = 0.0      # 0: report labels only (T6). T9: 0.5 = half report label, half T6's prediction
GRADED = False            # v13: train on the graded answers in labels_llm2.csv (G1). Needs LABELS_FILE
                          # = "labels_llm2.csv"; the script stops if the file has no grades
MULTI_GPU = False         # v10: OFF. Splitting each step across Kaggle's two T4s (v6-v9 default) MEASURED
                          # 14x slower: convnext_small 1.7 s/step on one GPU, 23.3 on two (speed check,
                          # 4 Oct). Each piece is two studies, so copying the model between cards costs
                          # far more than the second card saves. Keep it off unless a speed check says so.
PROGRESS_EVERY = 25       # v7: print speed and memory every this many steps. B1's first run (v6) died
                          # after 65 minutes without one epoch line, so nothing said slow or out of memory
TRIAL_STEPS = None        # TRIAL: e.g. 40 = one epoch of 40 steps, validated on 40 studies, then stop
GRAD_CHECKPOINT = False   # recompute activations in the backward pass: far less GPU memory, ~30% slower
SPEED_CHECK = False       # v8: time data loading and the network SEPARATELY (a few minutes), then stop
SPEED_STEPS = 10          # steps timed for each part of the speed check
EVALUATE = False          # v11: no training. Score the attached run's saved fold models (knee_model_fold<k>.pt)
                          # on their own held-out studies and the 58, plain and MIRRORED, and judge
                          # test-time mirroring (TTA). Attach the run's datasets and the caches it used.
TTA_MIN_GAIN = 0.002      # the TTA rule, set before the first run (guide 15.7)
SPEED_NETWORK = "gpu"     # v9: "gpu" = time the network only when a GPU is present, so the DATA half runs
                          # in a CPU notebook (Accelerator None) at no GPU quota; "always" = on CPU too
# B1 (guide 15.7): BACKBONE = "convnext_small", the 384 px caches (four b1-cache-* notebooks),
# TEACHER_WEIGHT = 0.5 with T9's datasets attached as the teacher.
# G1 (guide 15.7): LABELS_FILE = "labels_llm2.csv", GRADED = True, TEACHER_WEIGHT = 0.0, T9's 336 px
# caches (preprocess_images + preprocess_images_2), BACKBONE = "convnext_tiny".
WORKERS = 4

# ==== SHARED BLOCK: model ====================================================
# IDENTICAL in train_image_model.py and make_submission.py, enforced by a test.
# The submission must rebuild exactly the network that was trained and feed it
# exactly the same kind of input.
import numpy as np
import torch
import torch.nn as nn
import torchvision

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]

# ImageNet statistics collapsed to one grey channel. The backbone learned on
# ImageNet expects inputs scaled like its training photos.
GREY_MEAN, GREY_STD = 0.449, 0.226


def canonicalise(volume, laterality):
    """Mirror LEFT knees so every knee looks like a right knee.

    Medial and lateral are on opposite sides of the image for left and right
    knees. Without this the model has to learn every finding twice, once per
    side - and "Medial Meniscus" vs "Lateral Meniscus" is exactly the kind of
    distinction that depends on which side is which.

    After preprocessing, sagittal slices run along the patient's left-right
    axis, and coronal and axial image rows run left-right too. So mirroring is
    one reversal per plane. Unknown laterality is left untouched.

    Slots come in plane order, repeated for each series group: slot k is plane
    k % 3 (sagittal, coronal, axial, then the second series of each).
    """
    if laterality != "L":
        return volume
    mirrored = volume.copy()
    for k in range(len(volume)):
        if k % 3 == 0:
            mirrored[k] = mirrored[k][::-1]           # sagittal: reverse slice order
        else:
            mirrored[k] = mirrored[k][:, :, ::-1]     # coronal, axial: flip left-right
    return np.ascontiguousarray(mirrored)


def plane_mask(planes_bits, n_slots=3):
    """Which slots hold a series: bit k of planes_bits is slot k."""
    return np.array([bool(planes_bits & (1 << k)) for k in range(n_slots)])


BACKBONES = ("resnet18", "dinov2_small", "convnext_tiny", "convnext_small")


def build_encoder(backbone, pretrained, image_size):
    """(network turning one slice into a vector, that vector's length).

    resnet18:     torchvision's, pretrained on ImageNet's 1.2 million labelled
                  photos. 11.7 million weights, 512 numbers per slice.
    dinov2_small: a vision transformer (ViT-S/14) pretrained WITHOUT labels on
                  about 142 million images (Meta's DINOv2, Apache-2.0), via
                  timm. 21.6 million weights, 384 numbers per slice. It was
                  trained at 518 px; timm resizes its position table to
                  image_size. With pretrained=False nothing is downloaded: the
                  submission builds the empty network and loads our weights.
    convnext_tiny: a modern convolutional network (ConvNeXt-Tiny, MIT licence),
                  pretrained on ImageNet-22k (14 million photos, 21,841
                  classes) then ImageNet-1k, via timm. 27.8 million weights,
                  768 numbers per image. The T6 backbone.
    convnext_small: the same family and pretraining, deeper (27 blocks in its third
                  stage against 9). 49.5 million weights, 768 numbers per image.
                  The B1 backbone.
    """
    if backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Identity()
        return net, 512
    if backbone == "dinov2_small":
        import timm
        net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                                num_classes=0, img_size=image_size)
        return net, net.num_features
    if backbone == "convnext_tiny":
        import timm
        net = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0)
        return net, net.num_features
    if backbone == "convnext_small":
        import timm
        net = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0)
        return net, net.num_features
    raise ValueError(f"unknown backbone {backbone!r}; this script knows {BACKBONES}."
                     " A newer script may be needed.")


class KneeNet(nn.Module):
    """Every slice of all three planes -> one shared 2-D network -> attention.

    A finding may be visible on two or three slices out of seventy. Averaging
    over all slices would dilute it seventy-fold, so a small attention layer
    learns WHICH slices matter. The plane embedding tells the network which
    view a slice came from, since the same pixel pattern means different
    things in a sagittal and an axial image.
    """

    def __init__(self, n_labels=12, pretrained=False, n_slots=3, backbone="resnet18", image_size=224):
        super().__init__()
        self.encoder, dim = build_encoder(backbone, pretrained, image_size)
        # One learned tag per slot: which plane AND which kind of series (fat-
        # suppressed or not), since the same tissue looks different in each.
        self.plane_embed = nn.Parameter(torch.zeros(n_slots, dim))
        self.attend = nn.Linear(dim, 128)
        self.gate = nn.Linear(dim, 128)
        self.score = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, n_labels))

    def forward(self, x, mask):
        # x: (batch, slots, slices, H, W) uint8.  mask: (batch, slots) bool.
        b, p, s, h, w = x.shape
        images = (x.float() / 255.0 - GREY_MEAN) / GREY_STD
        images = images.reshape(b * p * s, 1, h, w).expand(-1, 3, -1, -1)
        features = self.encoder(images).reshape(b, p, s, -1)
        features = features + self.plane_embed[None, :, None, :]
        features = features.reshape(b, p * s, -1)

        logits = self.score(torch.tanh(self.attend(features)) * torch.sigmoid(self.gate(features)))
        logits = logits.squeeze(-1).float()
        keep = mask[:, :, None].expand(b, p, s).reshape(b, p * s)
        logits = logits.masked_fill(~keep, float("-inf"))
        # A study with no readable plane at all: attend uniformly instead of
        # producing NaN from a softmax over nothing.
        logits = logits.masked_fill(~keep.any(dim=1, keepdim=True), 0.0)
        weights = torch.softmax(logits, dim=1).to(features.dtype)
        return self.head((weights[..., None] * features).sum(dim=1))


# -----------------------------------------------------------------------------
# T6: 2.5-D WINDOWS (WindowNet). The design other teams measured at 0.91-0.92
# on the 58 (guide 15.6), written from scratch here.
# -----------------------------------------------------------------------------
# The backbone was pretrained on colour photos, so each window's three slices
# are scaled like the photos' red, green and blue channels.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def window_centres(n_slices):
    """Centre slice of every 2.5-D window in a slot: each needs a neighbour on both sides."""
    if n_slices < 3:
        raise ValueError(f"2.5-D windows need at least 3 slices per slot, got {n_slices}.")
    return np.arange(1, n_slices - 1)


def canonicalise_window(window, slot, laterality):
    """canonicalise() for ONE window (3, H, W): a left knee's window, mirrored.

    Mirroring a whole sagittal stack reverses the slice order, which turns the
    window centred on slice c into the window centred on n-1-c with its three
    slices in reverse order; coronal and axial windows are flipped left-right.
    The windows a mirrored volume contains are exactly these, so training on
    random windows and predicting from a mirrored volume see the same images.
    """
    if laterality != "L":
        return window
    return np.ascontiguousarray(window[::-1] if slot % 3 == 0 else window[:, :, ::-1])


class WindowNet(nn.Module):
    """Windows of three neighbouring slices -> one 2-D network -> one attention PER FINDING.

    Three things differ from KneeNet, each taken from the design that other
    teams measured at 0.91-0.92 on the 58:
    - a window is three NEIGHBOURING slices as the three colour channels, so
      the 2-D network sees a little depth instead of one flat slice;
    - each of the twelve findings has its OWN attention over the windows, so
      the windows that show an ACL do not compete with the ones that show a
      Baker's cyst for one shared set of weights;
    - in training, each study shows a random handful of its windows, different
      every epoch (the training script's job): more variety than the same 72
      slices every time, and much less work per study.
    A learned tag per slot says which plane and series a window came from.
    """

    def __init__(self, n_labels=12, pretrained=False, n_slots=6, backbone="convnext_tiny",
                 image_size=336):
        super().__init__()
        self.encoder, dim = build_encoder(backbone, pretrained, image_size)
        self.slot_embed = nn.Parameter(torch.zeros(n_slots, dim))
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Dropout(0.2),
                                    nn.Linear(256, n_labels))
        self.classify = nn.Parameter(torch.zeros(n_labels, dim))
        self.bias = nn.Parameter(torch.zeros(n_labels))
        nn.init.trunc_normal_(self.classify, std=0.02)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward_windows(self, windows, slots, valid, chunk=64):
        """windows (b, k, 3, H, W) uint8, slots (b, k) int, valid (b, k) bool -> (b, n_labels).

        Only valid windows go through the backbone (a missing series costs
        nothing), at most `chunk` at a time so a big batch cannot run out of memory.
        """
        b, k = valid.shape
        flat = windows.reshape(b * k, *windows.shape[2:])
        keep = valid.reshape(-1).nonzero().squeeze(1)
        parts = [self.encoder((flat[keep[i:i + chunk]].float() / 255.0 - self.mean) / self.std)
                 for i in range(0, len(keep), chunk)]
        features = torch.zeros(b * k, self.slot_embed.shape[1], device=windows.device,
                               dtype=parts[0].dtype if parts else torch.float32)
        if parts:
            features[keep] = torch.cat(parts)
        features = features.reshape(b, k, -1) + self.slot_embed[slots]
        h = self.norm(features)
        scores = self.attend(h).float()                                    # (b, k, findings)
        scores = scores.masked_fill(~valid[:, :, None], float("-inf"))
        # A study with no readable window: attend uniformly instead of NaN.
        scores = scores.masked_fill(~valid.any(dim=1)[:, None, None], 0.0)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.einsum("bkl,bkd->bld", weights, h.float())          # one vector per finding
        return (pooled * self.classify).sum(-1) + self.bias

    def forward(self, x, mask):
        """EVERY window of every present slot: x (b, slots, slices, H, W) uint8, mask (b, slots).

        The same call signature as KneeNet, so the submission and the
        training's validation use both models the same way.
        """
        b, p, s, h, w = x.shape
        centres = torch.as_tensor(window_centres(s), device=x.device)
        n = len(centres)
        windows = torch.stack([x[:, :, centres - 1], x[:, :, centres], x[:, :, centres + 1]], dim=3)
        slots = torch.arange(p, device=x.device).repeat_interleave(n).expand(b, -1)
        valid = mask[:, :, None].expand(b, p, n).reshape(b, p * n)
        return self.forward_windows(windows.reshape(b, p * n, 3, h, w), slots, valid)


def build_model(saved, pretrained=False):
    """The network a checkpoint was trained as, empty (weights not loaded)."""
    kind = saved.get("model_type", "slices")
    common = dict(pretrained=pretrained, n_slots=saved.get("n_slots", 3),
                  backbone=saved.get("backbone", "resnet18"), image_size=saved["size"])
    if kind == "windows":
        return WindowNet(len(LABELS), **common)
    if kind == "slices":
        return KneeNet(len(LABELS), **common)
    raise ValueError(f"unknown model type {kind!r}; a newer make_submission.py may be needed.")
# ==== END SHARED BLOCK: model ================================================


# =============================================================================
# RUN
# =============================================================================
import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

# v12: every line shown at once. A background run (Save & Run All) may hold printed
# lines back; the first EVALUATE run showed nothing for 8 hours.
import builtins
import functools
print = functools.partial(builtins.print, flush=True)
print(SCRIPT_VERSION)
SCRIPT_START = time.time()
INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
WORKING = Path(os.environ.get("KNEE_WORKING", "/kaggle/working"))
ID = "StudyInstanceUID"
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

SKIP_DIRS = {"train_series", "test_series"}


def find_file(name, attach_hint, max_depth=6):
    """Shallowest folders first, never into the DICOM folders."""
    level = [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name == name and entry.is_file():
                    return Path(entry.path)
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in SKIP_DIRS]
        level = deeper
    raise FileNotFoundError(f"{name} not found. Attach it: + Add Input -> {attach_hint}.")


COMP = find_file("train_series.csv", "the competition").parent
REPORT_LABELS = pd.read_csv(find_file(LABELS_FILE, "Your Work -> the notebook that made " + LABELS_FILE),
                            dtype={ID: str})
print(f"training labels: {LABELS_FILE}")


def check_graded(frame, labels):
    """GRADED needs a grade column per finding; returns {grade: count} over asserted findings."""
    missing = [f"{label}__grade" for label in labels if f"{label}__grade" not in frame]
    if missing:
        raise ValueError(f"GRADED = True, but {LABELS_FILE} has no grade columns ({missing[0]}, ...)."
                         ' Attach labels_llm v8\'s output and set LABELS_FILE = "labels_llm2.csv".')
    counts = {}
    for label in labels:
        asserted = frame[f"{label}__basis"] == "asserted"
        for grade, n in frame.loc[asserted, f"{label}__grade"].fillna("").astype(str).value_counts().items():
            counts[grade or "(no size)"] = counts.get(grade or "(no size)", 0) + int(n)
    return counts


if GRADED:
    print(f"graded targets: asserted findings by grade {check_graded(REPORT_LABELS, LABELS)}")


def find_all(pattern, max_depth=6):
    """Every file whose name matches the pattern, shallowest first, never into the DICOMs."""
    regex = re.compile(pattern)
    hits, level = [], [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            hits += [Path(e.path) for e in entries if regex.fullmatch(e.name) and e.is_file()]
            deeper += [Path(e.path) for e in entries if e.is_dir() and e.name not in SKIP_DIRS]
        level = deeper
    return hits


PLANE_NAMES = ("Sagittal", "Coronal", "Axial")
CACHE_KEYS = ("n_studies", "n_slices", "size", "crop_mm", "use_geometry", "span", "crop_centre")


def check_caches(caches):
    """Refuse caches that do not line up; return {(group, plane): cache name}.

    Each cache holds one series group (primary or secondary) and some or all
    planes (preprocess v9 CACHE_PLANES). They must all be prepared the same
    way and list the same studies in the same order, or slot k would
    silently hold another knee or a different kind of picture.
    """
    first, seen = caches[0], {}
    for cache in caches:
        config = cache["config"]
        for plane in config.get("planes", PLANE_NAMES):
            key = (config.get("group", "primary"), plane)
            if key in seen:
                raise ValueError(f"{key[0]} {plane} is in two attached caches ({seen[key]} and"
                                 f" {cache['name']}): attach only one of them.")
            seen[key] = cache["name"]
        for key in CACHE_KEYS:
            if config.get(key) != first["config"].get(key):
                raise ValueError(f"the caches differ in {key}: {first['config'].get(key)} ({first['name']})"
                                 f" vs {config.get(key)} ({cache['name']}). Build them all with the same"
                                 " preprocess settings.")
        same = (len(cache["index"]) == len(first["index"])
                and (cache["index"][ID].to_numpy() == first["index"][ID].to_numpy()).all())
        if not same:
            raise ValueError(f"{cache['name']} lists different studies, or in a different order,"
                             f" from {first['name']}.")
    missing = [plane for plane in PLANE_NAMES if ("primary", plane) not in seen]
    if missing:
        raise ValueError(f"no primary cache holds {', '.join(missing)}: attach every preprocess_images"
                         " notebook (one per CACHE_PLANES setting).")
    return seen


CACHES = []
for path in find_all(r"cache2?(_[SCA]+)?_config\.json"):
    prefix = path.name[: -len("_config.json")]
    config = json.loads(path.read_text())
    if not SECOND_SERIES and config.get("group", "primary") != "primary":
        continue
    CACHES.append({"name": f"{path.parent.name}/{prefix}", "config": config,
                   "images": path.parent / f"{prefix}_images.npy",
                   "index": pd.read_csv(path.parent / f"{prefix}_index.csv", dtype={ID: str})})
if not CACHES:
    raise FileNotFoundError("No image cache found. Attach it: + Add Input -> Your Work -> preprocess_images.")
HOLDERS = check_caches(CACHES)
if SECOND_SERIES and not all(("secondary", plane) in HOLDERS for plane in PLANE_NAMES):
    raise ValueError("SECOND_SERIES = True but not every plane of the secondary series is attached:"
                     " + Add Input -> the preprocess_images notebook(s) run with SLOT_GROUP = 'secondary'.")
# (group, plane) -> (the .npy file, which row of it holds that plane)
SOURCES = {(c["config"].get("group", "primary"), plane): (c["images"], k)
           for c in CACHES for k, plane in enumerate(c["config"].get("planes", PLANE_NAMES))}
CONFIG = CACHES[0]["config"]
for cache in CACHES:
    print(f"cache {cache['name']}: {cache['config'].get('group', 'primary')} series,"
          f" {', '.join(cache['config'].get('planes', PLANE_NAMES))}")


def planes_column(group):
    """The usual plane bits (bit k = PLANE_NAMES[k]) of one series group, joined across its caches."""
    bits = np.zeros(CONFIG["n_studies"], np.int64)
    for cache in CACHES:
        if cache["config"].get("group", "primary") == group:
            bits |= cache["index"]["planes"].to_numpy().astype(np.int64)
    return bits


# Study facts (side, row numbers) from the primary cache holding the sagittal plane.
INDEX = next(c for c in CACHES if HOLDERS[("primary", "Sagittal")] == c["name"])["index"].copy()
INDEX["planes"] = planes_column("primary")
INDEX["planes2"] = planes_column("secondary") if SECOND_SERIES else 0

print(f"inputs found in {time.time() - SCRIPT_START:.1f} s")
print(f"cache: {CONFIG['n_studies']} studies, {CONFIG['n_slices']} slices x {CONFIG['size']}px, "
      + (f"{CONFIG['crop_mm']} mm around the knee" if CONFIG.get("crop_mm") else "whole image")
      + (f", slices from {CONFIG['span'][0]:.0%}-{CONFIG['span'][1]:.0%} of each series"
         if CONFIG.get("span") else "")
      + f", crop centred on the {CONFIG.get('crop_centre', 'knee')}")
print(f"  made by: {CONFIG.get('script_version', 'unknown version')}")
if "span" not in CONFIG:
    raise ValueError("This cache was made by preprocess_images v6 or older (the T3/T4 cache). Windows"
                     " need v7 or later: re-run preprocess_images.py and attach that version.")
window_centres(CONFIG["n_slices"])          # at least 3 slices per slot, or a clear error now
if CONFIG["n_studies"] < 4000:
    print("  WARNING: this looks like a TRIAL cache (LIMIT was set). Fine for a test run only.")
if SECOND_SERIES:
    have = [f"{plane.lower()} {((INDEX['planes2'].to_numpy() >> k) & 1).mean():.0%}"
            for k, plane in enumerate(PLANE_NAMES)]
    print(f"second series: {', '.join(have)} of studies")
N_SLOTS = 6 if SECOND_SERIES else 3
N_SLICES, SIZE = CONFIG["n_slices"], CONFIG["size"]
CENTRES = window_centres(N_SLICES)
print(f"{N_SLOTS} slots x {len(CENTRES)} windows of 3 slices = up to {N_SLOTS * len(CENTRES)} windows"
      f" per study; {WINDOWS_PER_STUDY} random ones per study per training step")

# -----------------------------------------------------------------------------
# THE 58 ARE NEVER TRAINED ON, and they never choose anything.
# -----------------------------------------------------------------------------
TRUTH = pd.read_csv(COMP / "train.csv", dtype={ID: str})
REAL = TRUTH[TRUTH[LABELS].notna().any(axis=1)]
REAL_IDS = set(REAL[ID])
print(f"{len(REAL_IDS)} studies with real labels held out")

# Soft targets: how much to trust each report-derived label (see train_image_model.py).
SOFT = {"asserted": 0.95, "hedged": 0.75, "implied_by_effusion": 0.65,
        "denied": 0.02, "suppressed": 0.10, "absent": 0.10, "mentioned_only": 0.15}
HARD = {"asserted": 1.0, "hedged": 1.0, "implied_by_effusion": 1.0,
        "denied": 0.0, "suppressed": 0.0, "absent": 0.0, "mentioned_only": 0.0}
# v13 (GRADED): an asserted finding's soft target by its size. Same order as the
# graded score labels_llm v7 measured on the 58 (major > no size > minor), and
# every grade still above "hedged" (0.75).
GRADED_SOFT = {"major": 0.95, "": 0.90, "minor": 0.85}


def check_teacher(found, n_folds):
    """{fold: [paths]} of attached oof_fold<k>.csv -> one path per fold, or a clear error."""
    twice = {fold: [str(p) for p in paths] for fold, paths in found.items() if len(paths) > 1}
    if twice:
        raise ValueError(f"More than one run's held-out predictions for the same fold: {twice}."
                         " Attach only the teacher's (T6's) datasets.")
    missing = [fold for fold in range(n_folds) if fold not in found]
    if missing:
        raise FileNotFoundError(f"TEACHER_WEIGHT > 0 needs the teacher's oof_fold<k>.csv for every fold;"
                                f" missing folds {missing}. + Add Input -> Your Work -> T6's datasets.")
    return [found[fold][0] for fold in range(n_folds)]


def blend_targets(report_t, report_w, teacher, weight):
    """(1 - weight) x report target + weight x teacher, study by study.

    Where the report gave no label (weight 0) the teacher alone is the target;
    where the teacher has no prediction the report label stays as it was.
    """
    has = ~np.isnan(teacher).any(axis=1)
    targets, weights = report_t.copy(), report_w.copy()
    mixed = (1 - weight) * report_t + weight * np.nan_to_num(teacher)
    labelled = report_w > 0
    targets[has] = np.where(labelled[has], mixed[has], teacher[has])
    weights[has] = 1.0
    return targets.astype(np.float32), weights.astype(np.float32)


def derived_targets(frame, table, graded=False):
    """(targets, weights) arrays from the basis columns. no_text -> weight 0.

    graded=True: an asserted finding takes its target from GRADED_SOFT by its
    __grade column instead of the table (an unknown grade counts as no size).
    """
    targets = np.zeros((len(frame), len(LABELS)), np.float32)
    weights = np.zeros_like(targets)
    for j, label in enumerate(LABELS):
        basis = frame[f"{label}__basis"].fillna("no_text")
        column = basis.map(table).fillna(0.0)
        if graded:
            grades = frame[f"{label}__grade"].fillna("").astype(str)
            column = column.where(basis != "asserted", grades.map(GRADED_SOFT).fillna(GRADED_SOFT[""]))
        targets[:, j] = column.to_numpy(np.float32)
        weights[:, j] = basis.isin(table.keys()).to_numpy(np.float32)
    return targets, weights


# THE FOLDS. Shuffled once with SEED, then dealt out like cards, so the split is
# the same in every run and every notebook: fold 3 in one run is fold 3 in another.
pool = INDEX[(INDEX["planes"] > 0) & ~INDEX[ID].isin(REAL_IDS)].merge(REPORT_LABELS, on=ID)


def check_coverage(n_pool, n_expected, labels_file):
    """The fold split is dealt from the pool, so a label file missing studies changes every fold."""
    if n_pool != n_expected:
        raise ValueError(f"{labels_file} gives labels for {n_pool} of the {n_expected} studies with images."
                         " The folds would differ from every earlier run, so no comparison with T6 or T9"
                         " would be fair. Attach the label run that read all 4,407 reports.")


check_coverage(len(pool), int(((INDEX["planes"] > 0) & ~INDEX[ID].isin(REAL_IDS)).sum()), LABELS_FILE)
pool = pool.sort_values(ID).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
pool["fold"] = np.arange(len(pool)) % N_FOLDS
real_rows = INDEX[INDEX[ID].isin(REAL_IDS)].merge(REAL[[ID] + LABELS], on=ID)
real_t = real_rows[LABELS].to_numpy(np.float32)
bad = [f for f in FOLDS if not 0 <= f < N_FOLDS]
if bad:
    raise ValueError(f"FOLDS {bad} do not exist: folds are numbered 0 to {N_FOLDS - 1}.")
print(f"{len(pool)} report-labelled studies in {N_FOLDS} folds of about {len(pool) // N_FOLDS};"
      f" this run trains fold(s) {list(FOLDS)}")

TEACHER = None
if TEACHER_WEIGHT > 0:
    found = {}
    for path in find_all(r"oof_fold(\d+)\.csv"):
        found.setdefault(int(re.fullmatch(r"oof_fold(\d+)\.csv", path.name).group(1)), []).append(path)
    paths = check_teacher(found, N_FOLDS)
    TEACHER = pd.concat([pd.read_csv(p, dtype={ID: str}) for p in paths]).set_index(ID)[LABELS]
    covered = pool[ID].isin(TEACHER.index).mean()
    print(f"teacher: held-out predictions from {', '.join(str(p.parent.name) for p in paths)};"
          f" they cover {covered:.1%} of the {len(pool)} studies. Targets = {1 - TEACHER_WEIGHT:.2f} x report"
          f" + {TEACHER_WEIGHT:.2f} x teacher.")
    print("  NOTE: with a teacher, the derived AUC below is flattered. Judge this run on REAL AUC.")
    if covered < 0.9:
        raise ValueError(f"The teacher covers only {covered:.1%} of the studies: it is probably not T6"
                         " (a different fold split or label file).")


class Caches:
    """The attached image caches, each opened lazily once per loader worker (memory-mapped)."""

    def __init__(self):
        self.open = {}

    def slices(self, row_index, slot, first, last):
        path, k = SOURCES[("primary" if slot < 3 else "secondary", PLANE_NAMES[slot % 3])]
        if path not in self.open:
            self.open[path] = np.load(path, mmap_mode="r")
        return np.array(self.open[path][row_index, k, first:last])


class TrainWindows(Dataset):
    """A study as WINDOWS_PER_STUDY random windows, different every epoch.

    Only the slices those windows need are read from disk. A study with fewer
    windows than that repeats some, after using every one once.
    """

    def __init__(self, frame, targets, weights):
        self.frame = frame.reset_index(drop=True)
        self.targets, self.weights = targets, weights
        self.caches = Caches()

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        bits = int(row["planes"]) | (int(row["planes2"]) << 3)
        present = [(slot, int(c)) for slot in range(N_SLOTS) if bits >> slot & 1 for c in CENTRES]
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, ()).item()))
        order = np.concatenate([rng.permutation(len(present))
                                for _ in range(-(-WINDOWS_PER_STUDY // len(present)))])
        chosen = [present[j] for j in order[:WINDOWS_PER_STUDY]]
        windows = np.stack([self.caches.slices(int(row["index"]), slot, c - 1, c + 2) for slot, c in chosen])
        if CANONICALISE_LATERALITY:
            windows = np.stack([canonicalise_window(w, slot, row["laterality"])
                                for w, (slot, _) in zip(windows, chosen)])
        return (torch.from_numpy(windows), torch.tensor([slot for slot, _ in chosen]),
                torch.ones(len(chosen), dtype=torch.bool),
                torch.from_numpy(self.targets[i]), torch.from_numpy(self.weights[i]))


class WholeStudies(Dataset):
    """Every slice of every slot, for validation: the model then uses every window."""

    def __init__(self, frame, mirror=False):
        self.frame = frame.reset_index(drop=True)
        self.caches = Caches()
        self.mirror = mirror        # v11: the whole study mirrored, as if it were the other knee

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        volume = np.stack([self.caches.slices(int(row["index"]), slot, 0, N_SLICES)
                           for slot in range(N_SLOTS)])
        bits = int(row["planes"]) | (int(row["planes2"]) << 3)
        if CANONICALISE_LATERALITY:
            volume = canonicalise(volume, row["laterality"])
        if self.mirror:
            volume = canonicalise(volume, "L")
        return torch.from_numpy(volume), torch.from_numpy(plane_mask(bits, N_SLOTS))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", torch.cuda.get_device_name(0) if device.type == "cuda"
      else "CPU" + (" (speed check: the data half only)" if SPEED_CHECK else " - enable a GPU"))
use_amp = device.type == "cuda"
real_loader = DataLoader(WholeStudies(real_rows), batch_size=4, num_workers=WORKERS)


@torch.no_grad()
def predict(model, data):
    model.eval()
    out = []
    for volume, mask in data:
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(volume.to(device), mask.to(device))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


def aucs(truth, scores):
    """Per-finding AUC, NaN where a finding has only one class present."""
    result = []
    for j in range(len(LABELS)):
        keep = ~np.isnan(truth[:, j])
        t = truth[keep, j]
        result.append(roc_auc_score(t, scores[keep, j]) if len(np.unique(t)) == 2 else np.nan)
    return np.array(result)


def mean_auc(per_label):
    """Average over the findings that could be scored; NaN if none could (trial runs)."""
    scored = per_label[~np.isnan(per_label)]
    return float(scored.mean()) if len(scored) else float("nan")


def save_predictions(path, ids, scores, fold):
    frame = pd.DataFrame(scores, columns=LABELS)
    frame.insert(0, ID, list(ids))
    frame["fold"] = fold
    frame.to_csv(path, index=False)


class TrainStep(nn.Module):
    """The training pass as forward(), so DataParallel can split it across GPUs.

    DataParallel divides only forward()'s arguments between the GPUs, and
    WindowNet trains through forward_windows(). Autocast is switched on inside,
    in each GPU's own thread, so every copy runs in half precision.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, windows, slots, valid):
        with torch.autocast(windows.device.type, enabled=windows.is_cuda):
            return self.net.forward_windows(windows, slots, valid)


def spread(module):
    """module on every GPU (DataParallel) when MULTI_GPU and there are two or more; else as is."""
    if MULTI_GPU and torch.cuda.device_count() > 1:
        return nn.DataParallel(module)
    return module


def resources():
    """Peak GPU memory per card since the last reset, and the machine's RAM in use."""
    parts = []
    if torch.cuda.is_available():
        peaks = [torch.cuda.max_memory_allocated(i) / 2 ** 30 for i in range(torch.cuda.device_count())]
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        parts.append("GPU peak " + " / ".join(f"{p:.1f}" for p in peaks) + f" of {total:.0f} GB")
    try:
        import psutil
        memory = psutil.virtual_memory()
        parts.append(f"RAM {memory.used / 2 ** 30:.1f} of {memory.total / 2 ** 30:.0f} GB")
    except ImportError:
        pass
    return ", ".join(parts)


def ram_used():
    try:
        import psutil
        return psutil.virtual_memory().used / 2 ** 30
    except ImportError:
        return float("nan")


def speed_check():
    """Time the two halves of a training step apart, so the slow one is known.

    B1's 40-step trial ran 25.8 s/step (T7: about 1.5) with RAM rising about
    0.2 GB a step, and the log could not say whether the DATA (reading the
    caches) or the NETWORK (ConvNeXt-Small at 384 px, one or two GPUs) was slow.
    The data part reads real batches with no GPU work; the network part trains
    on one fixed random batch already on the GPU, so no reading is involved.
    """
    print(f"\n{'=' * 70}\n  SPEED CHECK: {SPEED_STEPS} steps per part, {BATCH} studies a step\n{'=' * 70}")
    rows = pool[pool["fold"] != 0]
    targets, weights = derived_targets(rows, SOFT)
    loader = DataLoader(TrainWindows(rows, targets, weights), batch_size=BATCH, shuffle=True,
                        num_workers=WORKERS, pin_memory=use_amp, drop_last=True)
    before, started = ram_used(), None
    for n, _ in enumerate(loader):
        if n == 0:
            started = time.time()                       # the first batch includes starting the workers
        if n == SPEED_STEPS:
            break
    data = (time.time() - started) / SPEED_STEPS
    print(f"  DATA     {data:6.1f} s/step  ({WORKERS} workers reading the caches; RAM"
          f" {before:.1f} -> {ram_used():.1f} GB)", flush=True)

    if device.type != "cuda" and SPEED_NETWORK != "always":
        print(f"  NETWORK  skipped: no GPU (SPEED_NETWORK = {SPEED_NETWORK!r}). One epoch is"
              f" {len(rows) // BATCH} steps, so reading alone takes about {data * (len(rows) // BATCH) / 60:.0f} min"
              " per epoch. Paste this whole block back.")
        return
    gpus = [1, 2] if torch.cuda.device_count() > 1 else [1]
    results = {}
    for backbone in dict.fromkeys([BACKBONE, "convnext_tiny"]):
        for n_gpus in gpus:
            torch.manual_seed(0)
            net = WindowNet(len(LABELS), pretrained=False, n_slots=N_SLOTS, backbone=backbone,
                            image_size=SIZE).to(device)
            if GRAD_CHECKPOINT:
                net.encoder.set_grad_checkpointing(True)
            step = TrainStep(net)
            if n_gpus > 1:
                step = nn.DataParallel(step)
            optimiser = torch.optim.AdamW(net.parameters(), lr=1e-5)
            windows = torch.randint(0, 256, (BATCH, WINDOWS_PER_STUDY, 3, SIZE, SIZE), dtype=torch.uint8,
                                    device=device)
            slots = torch.zeros(BATCH, WINDOWS_PER_STUDY, dtype=torch.long, device=device)
            valid = torch.ones(BATCH, WINDOWS_PER_STUDY, dtype=torch.bool, device=device)
            target = torch.rand(BATCH, len(LABELS), device=device)
            if device.type == "cuda":
                for i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(i)
            for n in range(1 + SPEED_STEPS):
                if n == 1:                               # the first step includes start-up work
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    started = time.time()
                optimiser.zero_grad(set_to_none=True)
                for part in range(0, BATCH, MICRO_BATCH):
                    piece = slice(part, part + MICRO_BATCH)
                    logits = step(windows[piece], slots[piece], valid[piece])
                    F.binary_cross_entropy_with_logits(logits.float(), target[piece]).backward()
                optimiser.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = (time.time() - started) / SPEED_STEPS
            results[(backbone, n_gpus)] = seconds
            print(f"  NETWORK  {seconds:6.1f} s/step  {backbone} at {SIZE} px on {n_gpus} GPU(s)   {resources()}",
                  flush=True)
            del net, step, optimiser, windows
            if device.type == "cuda":
                torch.cuda.empty_cache()

    steps = len(rows) // BATCH
    best = min((s, k) for k, s in results.items() if k[0] == BACKBONE)
    print(f"\n  one epoch is {steps} steps. A step waits for the slower of DATA and NETWORK:")
    for (backbone, n_gpus), seconds in results.items():
        print(f"    {backbone} on {n_gpus} GPU(s): about {max(data, seconds) * steps / 60:.0f} min per epoch"
              f" (training only)")
    limit = "DATA (reading the caches)" if data > best[0] else "the NETWORK"
    print(f"  the limit for {BACKBONE}: {limit}. Paste this whole block back.")


def by_fold(truth, scores, folds, rows=None):
    """Mean over folds of each fold's macro AUC: each fold is a different model (mistake 41)."""
    rows = np.arange(len(truth)) if rows is None else rows
    values = []
    for f in np.unique(folds):
        pick = rows[folds[rows] == f]
        values.append(mean_auc(aucs(truth[pick], scores[pick])))
    return float(np.nanmean(values))


def paired_gain(truth, new, old, folds, n_boot=1000, seed=0):
    """new minus old, fold by fold, with a paired bootstrap 95% interval (studies redrawn within folds)."""
    rng = np.random.default_rng(seed)
    members = [np.where(folds == f)[0] for f in np.unique(folds)]
    gain = by_fold(truth, new, folds) - by_fold(truth, old, folds)
    draws = []
    for _ in range(n_boot):
        rows = np.concatenate([rng.choice(m, len(m)) for m in members])
        draws.append(by_fold(truth, new, folds, rows) - by_fold(truth, old, folds, rows))
    draws = np.array(draws)
    draws = draws[np.isfinite(draws)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return gain, float(low), float(high), float(np.mean(draws > 0))


def evaluate_saved():
    """Score the attached fold models plain and mirrored (test-time augmentation), and judge it.

    Each fold model scores its own held-out studies, so the 4,349 are scored by
    a model that never trained on them. Plain and mirrored use the same model
    and studies, so their difference is the mirroring alone. The plain scores
    must reproduce the derived AUC each checkpoint saved at training: the check
    that this is the same split, the same caches and the same model.
    """
    found = {}
    for path in find_all(r"knee_model_fold(\d+)\.pt"):
        found.setdefault(int(re.fullmatch(r"knee_model_fold(\d+)\.pt", path.name).group(1)), []).append(path)
    twice = {f: [str(p) for p in ps] for f, ps in found.items() if len(ps) > 1}
    if twice:
        raise ValueError(f"More than one model for the same fold: {twice}. Attach one run's datasets only.")
    if not found:
        raise FileNotFoundError("EVALUATE needs a run's knee_model_fold<k>.pt: + Add Input -> its datasets.")
    print(f"\n{'=' * 70}\n  EVALUATE: fold models {sorted(found)}, plain and mirrored\n{'=' * 70}")
    rows_by_fold, plain, flip, folds_col, real_plain, real_flip = [], [], [], [], [], []
    for fold, (path,) in sorted(found.items()):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        for key, here in (("n_slices", N_SLICES), ("size", SIZE), ("n_slots", N_SLOTS)):
            if saved.get(key) != here:
                raise ValueError(f"fold {fold}'s model was trained with {key} = {saved.get(key)}, but the"
                                 f" attached caches give {here}: attach the caches that run used.")
        if saved.get("fold") != fold or saved.get("n_folds", N_FOLDS) != N_FOLDS:
            raise ValueError(f"{path.name} says fold {saved.get('fold')} of {saved.get('n_folds')}; this split"
                             f" is fold {fold} of {N_FOLDS}.")
        net = build_model(saved).to(device)
        net.load_state_dict(saved["model"])
        held = pool[pool["fold"] == fold]
        loader = lambda frame, m: DataLoader(WholeStudies(frame, mirror=m), batch_size=4, num_workers=WORKERS)
        started = time.time()
        print(f"  fold {fold}: model loaded ({saved.get('backbone')}); scoring {len(held)} held-out studies plain ...")
        p = predict(net, loader(held, False))
        print(f"  fold {fold}: plain done in {(time.time() - started) / 60:.1f} min; now mirrored ...")
        q = predict(net, loader(held, True))
        rp, rq = predict(net, loader(real_rows, False)), predict(net, loader(real_rows, True))
        truth, weight = derived_targets(held, HARD)
        truth[weight == 0] = np.nan
        again = mean_auc(aucs(truth, p))
        stored = saved.get("derived_auc", float("nan"))
        print(f"  fold {fold}: {len(held)} held-out studies, {(time.time() - started) / 60:.1f} min;"
              f" plain derived AUC {again:.4f} (saved at training: {stored:.4f})"
              + ("" if abs(again - stored) < 0.002 or (again != again and stored != stored)
                 else "   <- DIFFERS: wrong caches, split or labels?"))
        rows_by_fold.append(truth); plain.append(p); flip.append(q)
        folds_col.append(np.full(len(held), fold)); real_plain.append(rp); real_flip.append(rq)
        save_predictions(WORKING / f"tta_fold{fold}.csv", held[ID], (p + q) / 2, fold)
        del net
    truth, folds = np.concatenate(rows_by_fold), np.concatenate(folds_col)
    plain, flip = np.concatenate(plain), np.concatenate(flip)
    both = (plain + flip) / 2
    gain, low, high, wins = paired_gain(truth, both, plain, folds)
    print(f"\n  DERIVED, {len(truth)} held-out studies, fold by fold:")
    print(f"    plain {by_fold(truth, plain, folds):.4f}   mirrored alone {by_fold(truth, flip, folds):.4f}"
          f"   plain + mirrored {by_fold(truth, both, folds):.4f}")
    print(f"    TTA minus plain: {gain:+.4f}   95% interval [{low:+.4f}, {high:+.4f}]   ahead in {wins:.0%}")
    per_plain = np.nanmean([aucs(truth[folds == f], plain[folds == f]) for f in np.unique(folds)], axis=0)
    per_both = np.nanmean([aucs(truth[folds == f], both[folds == f]) for f in np.unique(folds)], axis=0)
    print("    per finding: " + "  ".join(f"{label[:8]} {b - a:+.3f}" for label, a, b in
                                         zip(LABELS, per_plain, per_both)))
    rp, rq = np.mean(real_plain, axis=0), np.mean(real_flip, axis=0)
    r_plain, r_both = mean_auc(aucs(real_t, rp)), mean_auc(aucs(real_t, (rp + rq) / 2))
    r_gain, r_low, r_high, _ = paired_gain(real_t, (rp + rq) / 2, rp, np.zeros(len(real_t), int))
    print(f"\n  REAL, the 58, the {len(found)} folds averaged: plain {r_plain:.4f}   plain + mirrored {r_both:.4f}"
          f"   gain {r_gain:+.4f}  [{r_low:+.4f}, {r_high:+.4f}]")
    passed = gain >= TTA_MIN_GAIN and low > 0 and r_gain >= 0
    print(f"\n  VERDICT: {'PASS' if passed else 'FAIL'}. The rule, set before the first run: the derived gain"
          f" >= {TTA_MIN_GAIN} with its interval above zero, and no loss on the 58."
          + ("  Turn TTA_MIRROR on in make_submission." if passed else "  Submissions stay plain."))


def train_fold(fold, minutes_left):
    """Train one fold; save its best checkpoint and predictions. Returns a summary dict."""
    train_rows, valid_rows = pool[pool["fold"] != fold], pool[pool["fold"] == fold]
    train_t, train_w = derived_targets(train_rows, SOFT, graded=GRADED)
    if TEACHER is not None:
        teacher = TEACHER.reindex(train_rows[ID]).to_numpy(np.float32)
        report_mean = float((train_t * train_w).sum() / max(train_w.sum(), 1))
        train_t, train_w = blend_targets(train_t, train_w, teacher, TEACHER_WEIGHT)
        print(f"  training targets with the teacher: mean {(train_t * train_w).sum() / max(train_w.sum(), 1):.3f}"
              f" (report labels alone: {report_mean:.3f})")
    if TRIAL_STEPS:
        valid_rows = valid_rows.iloc[:40]
        print(f"  TRIAL: one epoch of at most {TRIAL_STEPS} steps, validated on {len(valid_rows)} studies")
    valid_t, valid_w = derived_targets(valid_rows, HARD)
    valid_t[valid_w == 0] = np.nan
    print(f"\n{'=' * 70}\n  FOLD {fold}: train {len(train_rows)}   validate on derived {len(valid_rows)}"
          f"   validate on REAL {len(real_rows)}\n{'=' * 70}")
    train_loader = DataLoader(TrainWindows(train_rows, train_t, train_w), batch_size=BATCH, shuffle=True,
                              num_workers=WORKERS, pin_memory=use_amp, drop_last=True)
    valid_loader = DataLoader(WholeStudies(valid_rows), batch_size=4, num_workers=WORKERS)

    torch.manual_seed(SEED + fold)
    try:
        model = WindowNet(len(LABELS), pretrained=PRETRAINED, n_slots=N_SLOTS, backbone=BACKBONE,
                          image_size=SIZE).to(device)
    except Exception as exc:
        raise RuntimeError(f"Could not build {BACKBONE} with its pretrained weights ({exc}). In Kaggle:"
                           " Settings -> Internet -> On. (Only the TRAINING notebook needs it.)") from exc
    if GRAD_CHECKPOINT:
        if not hasattr(model.encoder, "set_grad_checkpointing"):
            raise ValueError(f"GRAD_CHECKPOINT is not available for {BACKBONE}")
        model.encoder.set_grad_checkpointing(True)
        print("  gradient checkpointing on: less GPU memory, about 30% slower")
    step, infer = spread(TrainStep(model)), spread(model)
    if isinstance(step, nn.DataParallel):
        print(f"  training on {torch.cuda.device_count()} GPUs; each takes a share of every"
              f" {MICRO_BATCH}-study piece")
    # Rare findings would be easy to ignore; pos_weight pushes back, capped
    # because the labels are noisy.
    positives = (train_t * train_w).sum(0)
    negatives = ((1 - train_t) * train_w).sum(0)
    pos_weight = torch.tensor(np.clip(negatives / np.maximum(positives, 1), 1.0, 10.0), device=device)
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    groups = [{"params": list(model.encoder.parameters()), "lr": BACKBONE_LR},
              {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": LR}]
    optimiser = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=[BACKBONE_LR, LR],
                                                   total_steps=max(1, EPOCHS * len(train_loader)),
                                                   pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    path = WORKING / f"knee_model_fold{fold}.pt"
    best, started = None, time.time()
    for epoch in range(1 if TRIAL_STEPS else EPOCHS):
        model.train()
        epoch_start, total, skipped = time.time(), 0.0, 0
        n_steps = min(len(train_loader), TRIAL_STEPS or len(train_loader))
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        for n, (windows, slots, valid, target, weight) in enumerate(train_loader, start=1):
            if n > n_steps:
                break
            windows, slots, valid = windows.to(device), slots.to(device), valid.to(device)
            target, weight = target.to(device), weight.to(device)
            # Brightness jitter per study: 16 sites, 16 ideas of "normal" contrast.
            gain = torch.empty(len(windows), 1, 1, 1, 1, device=device).uniform_(0.85, 1.15)
            windows = (windows.float() * gain).clamp_(0, 255)
            optimiser.zero_grad(set_to_none=True)
            denominator = weight.sum().clamp(min=1)
            loss_value = 0.0
            for part in range(0, len(windows), MICRO_BATCH):
                piece = slice(part, part + MICRO_BATCH)
                logits = step(windows[piece], slots[piece], valid[piece])
                loss = F.binary_cross_entropy_with_logits(logits.float(), target[piece],
                                                          pos_weight=pos_weight, reduction="none")
                loss = (loss * weight[piece]).sum() / denominator
                scaler.scale(loss).backward()
                loss_value += loss.item()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimiser)
            scaler.update()
            skipped += int(scaler.get_scale() < scale)     # an overflow: this step was skipped
            schedule.step()
            total += loss_value
            if n == 1 or n % PROGRESS_EVERY == 0 or n == n_steps:
                seconds = (time.time() - epoch_start) / n
                print(f"    step {n}/{n_steps}  {seconds:.1f} s/step  about {seconds * (n_steps - n) / 60:.0f} min"
                      f" left in this epoch   {resources()}", flush=True)

        validation_start = time.time()
        valid_scores = predict(infer, valid_loader)
        real_scores = predict(infer, real_loader)
        print(f"    validation: {len(valid_rows) + len(real_rows)} studies in"
              f" {(time.time() - validation_start) / 60:.1f} min   {resources()}", flush=True)
        derived_auc = mean_auc(aucs(valid_t, valid_scores))
        real_per_label = aucs(real_t, real_scores)
        real_auc = mean_auc(real_per_label)
        marker = ""
        current = derived_auc if derived_auc == derived_auc else -np.inf
        if best is None or current > best["score"]:
            marker = "  <- best so far, saved"
            best = {"score": current, "epoch": epoch, "derived_auc": derived_auc, "real_auc": real_auc,
                    "real_per_label": real_per_label}
            torch.save({"model": model.state_dict(), "labels": LABELS, "model_type": "windows",
                        "n_slices": N_SLICES, "size": SIZE, "crop_mm": CONFIG.get("crop_mm"),
                        "use_geometry": CONFIG.get("use_geometry", False), "span": CONFIG.get("span"),
                        "crop_centre": CONFIG.get("crop_centre", "knee"),
                        "n_slots": N_SLOTS, "second_series": SECOND_SERIES, "backbone": BACKBONE,
                        "canonicalise_laterality": CANONICALISE_LATERALITY,
                        "arch": f"{BACKBONE}-windows-v1", "epoch": epoch, "fold": fold,
                        "teacher_weight": TEACHER_WEIGHT, "labels_file": LABELS_FILE, "graded": GRADED,
                        "n_folds": N_FOLDS, "derived_auc": derived_auc, "real_auc": real_auc,
                        "real_auc_per_label": real_per_label.tolist(),
                        "script_version": SCRIPT_VERSION}, path)
            save_predictions(WORKING / f"oof_fold{fold}.csv", valid_rows[ID], valid_scores, fold)
            save_predictions(WORKING / f"real_fold{fold}.csv", real_rows[ID], real_scores, fold)
        minutes = (time.time() - epoch_start) / 60
        print(f"fold {fold}  epoch {epoch:2d}  loss {total / max(1, n_steps):.4f}"
              f"  derived AUC {derived_auc:.3f}  REAL AUC {real_auc:.3f}  ({minutes:.1f} min"
              + (f", {skipped} steps skipped on overflow" if skipped else "") + f"){marker}")
        if (time.time() - started) / 60 + minutes * 1.2 > minutes_left:
            print(f"stopping fold {fold}: another epoch would pass the time budget")
            break
    return {"fold": fold, **best, "minutes": (time.time() - started) / 60}


# =============================================================================
# TRAIN every fold asked for, as long as the time budget allows
# =============================================================================
summaries = []
if SPEED_CHECK:
    speed_check()
if EVALUATE:
    evaluate_saved()
for fold in (() if SPEED_CHECK or EVALUATE else FOLDS):
    minutes_left = TIME_BUDGET_MIN - (time.time() - SCRIPT_START) / 60
    if summaries and summaries[-1]["minutes"] * 1.1 > minutes_left:
        print(f"\nnot starting fold {fold}: about {summaries[-1]['minutes']:.0f} min needed,"
              f" {minutes_left:.0f} left. Train it in another run: FOLDS = {tuple(FOLDS[FOLDS.index(fold):])}")
        break
    summaries.append(train_fold(fold, minutes_left))

# =============================================================================
# REPORT
# =============================================================================
if summaries:
    print("\n" + "=" * 70)
    print("  fold   best epoch   derived AUC   REAL AUC (58)   minutes")
    for s in summaries:
        print(f"  {s['fold']:>4}   {s['epoch']:>10}   {s['derived_auc']:>11.3f}   {s['real_auc']:>13.3f}"
              f"   {s['minutes']:>7.0f}")
    print("=" * 70)
    # Per finding for EVERY fold, not just the last: v1 printed only the last fold,
    # and one fold's PF OA (0.830) was read as the pattern when the other four
    # folds all sat near 0.79 (mistake 37).
    columns = {f"fold {s['fold']}": s["real_per_label"] for s in summaries}
    if len(summaries) > 1:
        # The folds' average, as the submission will make it: usually better than any one fold.
        mean = np.mean([pd.read_csv(WORKING / f"real_fold{s['fold']}.csv")[LABELS].to_numpy()
                        for s in summaries], axis=0)
        columns["averaged"] = aucs(real_t, mean)
        print(f"  the {len(summaries)} folds averaged: REAL AUC {mean_auc(columns['averaged']):.3f}")
    print("  Per finding, on the 58 real labels:")
    print("    " + " " * 18 + "".join(f"{name:>10}" for name in columns))
    for j, label in enumerate(LABELS):
        print(f"    {label:18}" + "".join("       n/a" if values[j] != values[j] else f"{values[j]:10.3f}"
                                           for values in columns.values()))
    print("""
  0.5 is a coin flip, 1.0 is perfect ranking. With only 58 studies each number
  moves about 0.02 between runs: look at the pattern, not the third decimal.
  Compare with T3 (REAL AUC 0.868, one model) and the E2 ensemble (0.891).

Next: Save Version -> Save & Run All so the knee_model_fold*.pt files are kept.
To keep a fold's model when this notebook gets a newer version, download it and
upload it as a new private dataset (never "Add version" on an existing one).
""")
