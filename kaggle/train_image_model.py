# =============================================================================
# TRAIN IMAGE MODEL  -  step 3 of 4, one self-contained script
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator GPU (T4 x2 or P100),  Internet ON
#   + Add Input -> the competition
#   + Add Input -> Your Work -> labels_from_reports     (step 1)
#   + Add Input -> Your Work -> preprocess_images       (step 2)
#   + Add Input -> Your Work -> preprocess_images_2     (step 2, SLOT_GROUP secondary;
#                                                        only when SECOND_SERIES = True)
# Internet is needed ONCE, to download the pretrained starting weights (ResNet18 or DINOv2).
# Runtime on a T4: ResNet18 roughly 3-5 minutes per epoch; DINOv2 several times
# that (an estimate until the first run says). It stops by itself before
# TIME_BUDGET_MIN minutes, so it cannot overrun the 9-hour GPU session.
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES
#
# Teaches a network to look at a knee MRI and give twelve probabilities, one
# per finding. It learns from the labels step 1 pulled out of ~4,350 reports,
# and is MEASURED on the 58 studies with real labels, which it never sees.
#
# The network: a pretrained image network (BACKBONE: ResNet18, trained on
# ordinary labelled photos, or DINOv2, trained without labels on far more
# images) looks at every slice of every plane. A small attention layer then decides which slices matter, and
# a final layer turns that into twelve scores.
# =============================================================================
#
# PIPELINE - four notebooks, run in this order:
#
#   1  labels_from_reports.py   CPU  Internet OFF   reports        -> labels CSV
#   2  preprocess_images.py     CPU  Internet OFF   569 GB DICOMs  -> ~8 GB image cache 
#   3  train_image_model.py     GPU  Internet ON    labels + cache -> model checkpoint
#   4  make_submission.py       GPU  Internet OFF   model + test   -> submission.csv
#
# Steps 1 and 2 do not depend on each other: run them at the same time.
#
# Each later step reads an earlier step's SAVED OUTPUT. To make output
# available: in the finished notebook click  Save Version -> Save & Run All.
# It runs in the background and you can close the tab. Then in the next
# notebook:  + Add Input -> Your Work -> pick that notebook.
# Nothing is downloaded and nothing is uploaded.

# =============================================================================
# SETTINGS - the only lines you should normally change
# =============================================================================
SCRIPT_VERSION = "train_image_model.py  v9  (2026-09-27)"

LABELS_FILE = "labels_llm.csv"   # language-model reader (T2: +0.125). "labels_from_reports.csv" = rule reader

BACKBONE = "dinov2_small"  # the network that reads each slice. "resnet18" = T1 to T4
SECOND_SERIES = False     # also read the second series per plane (cache2_*, preprocess_images_2):
                          # 6 slots per study instead of 3 (T4). False = one series per plane (T3)
EPOCHS = 12
BATCH = 4                 # studies per optimiser step
MICRO_BATCH = 1           # studies per pass through the GPU; gradients add up to BATCH.
                          # DINOv2 keeps ~61 MB per image for the backward pass (ResNet18 ~23),
                          # so 1 study x 72 images ~4.4 GB; 2 would be ~9 GB of a T4's 15
LR = 3e-4                 # learning rate: how big each correction is
# A pretrained transformer's features are easily wrecked by a learning rate
# that suits ResNet18, so its own weights move 10x more gently than the new
# layers on top. The standard way to fine-tune one; ResNet18 keeps 1x (as T1-T4).
BACKBONE_LR_SCALE = {"resnet18": 1.0, "dinov2_small": 0.1}
PRETRAINED = True         # start from ImageNet weights (needs Internet ON)
CANONICALISE_LATERALITY = True   # mirror left knees onto right ones
TIME_BUDGET_MIN = 480     # stop before this many minutes (GPU sessions allow 540)
VALID_FRACTION = 0.1      # share of report-labelled studies held back to pick the best epoch
SEED = 42                 # fixes the random choices, so a re-run is comparable
WORKERS = 2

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
import time
from pathlib import Path

import pandas as pd
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

print(SCRIPT_VERSION)
SCRIPT_START = time.time()
INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
WORKING = Path(os.environ.get("KNEE_WORKING", "/kaggle/working"))
ID = "StudyInstanceUID"
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Shallowest folders first, never into the 29,000 DICOM folders: on Kaggle's
# network storage a full walk costs minutes (see the volume block's note).
SKIP_DIRS = {"train_series", "test_series"}


def find_file(name, attach_hint, max_depth=6):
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
IMAGES = find_file("cache_images.npy", "Your Work -> the preprocess_images notebook")
INDEX = pd.read_csv(find_file("cache_index.csv", "the preprocess_images notebook"), dtype={ID: str})
CONFIG = json.loads(find_file("cache_config.json", "the preprocess_images notebook").read_text())
REPORT_LABELS = pd.read_csv(find_file(LABELS_FILE,
                                      "Your Work -> the notebook that made " + LABELS_FILE),
                            dtype={ID: str})
print(f"training labels: {LABELS_FILE}")


def check_second_cache(config, config2, index, index2):
    """Refuse a second cache that does not line up with the first.

    Row i of each cache must be the same study, prepared at the same size
    with the same crop, or slot 4 would silently hold another knee.
    """
    if config2.get("group") != "secondary":
        raise ValueError("cache2 was not made with SLOT_GROUP = 'secondary'.")
    for key in ("n_studies", "n_slices", "size", "crop_mm", "use_geometry"):
        if config.get(key) != config2.get(key):
            raise ValueError(f"the two caches differ in {key}: {config.get(key)} vs {config2.get(key)}."
                             " Build both with the same preprocess settings.")
    if len(index) != len(index2) or not (index[ID].to_numpy() == index2[ID].to_numpy()).all():
        raise ValueError("the two caches list different studies, or in a different order.")


print(f"inputs found in {time.time() - SCRIPT_START:.1f} s")
print(f"cache: {CONFIG['n_studies']} studies, {CONFIG['n_slices']} slices x {CONFIG['size']}px, "
      + (f"{CONFIG['crop_mm']} mm around the knee" if CONFIG.get("crop_mm") else "whole image"))
print(f"  made by: {CONFIG.get('script_version', 'unknown version')}")
if " v1 " in CONFIG.get("script_version", ""):
    print("  WARNING: this cache was made by preprocess v1, which found the knee's side for")
    print("  only about half the studies. Re-run preprocess_images.py v2 and re-attach it.")
if CONFIG["n_studies"] < 4000:
    print("  WARNING: this looks like a TRIAL cache (LIMIT was set). Fine for a test run only.")

IMAGES2 = None
if SECOND_SERIES:
    hint = "Your Work -> preprocess_images_2 (the same script with SLOT_GROUP = 'secondary')"
    IMAGES2 = find_file("cache2_images.npy", hint)
    INDEX2 = pd.read_csv(find_file("cache2_index.csv", hint), dtype={ID: str})
    CONFIG2 = json.loads(find_file("cache2_config.json", hint).read_text())
    check_second_cache(CONFIG, CONFIG2, INDEX, INDEX2)
    INDEX["planes2"] = INDEX2["planes"].to_numpy()
    have = [f"{plane} {((INDEX2['planes'].to_numpy() >> k) & 1).mean():.0%}"   # numpy: pandas has no >>
            for k, plane in enumerate(("sagittal", "coronal", "axial"))]
    print(f"second series (cache2): {', '.join(have)} of studies  ->  6 slots per study")
N_SLOTS = 6 if SECOND_SERIES else 3

# -----------------------------------------------------------------------------
# THE 58 ARE NEVER TRAINED ON
#
# They are the only real labels there are. Train on them and there is nothing
# honest left to measure with - every score would be the model grading its own
# homework. So they are held out completely, and the model trains only on the
# labels we derived from reports.
# -----------------------------------------------------------------------------
TRUTH = pd.read_csv(COMP / "train.csv", dtype={ID: str})
REAL = TRUTH[TRUTH[LABELS].notna().any(axis=1)]
REAL_IDS = set(REAL[ID])
print(f"{len(REAL_IDS)} studies with real labels held out for validation")

# -----------------------------------------------------------------------------
# SOFT TARGETS - how much to trust each derived label
#
# A label extracted from a report is not a fact. "asserted" (the report said
# so) is much more trustworthy than "absent" (the report never mentioned it,
# which usually but not always means normal). Instead of pretending every
# derived label is certain, each becomes a probability. The model is then
# pushed hard where the report was clear and gently where it was not - a
# standard way to train on noisy labels without memorising their mistakes.
# -----------------------------------------------------------------------------
SOFT = {"asserted": 0.95, "hedged": 0.75, "implied_by_effusion": 0.65,
        "denied": 0.02, "suppressed": 0.10, "absent": 0.10, "mentioned_only": 0.15}
HARD = {"asserted": 1.0, "hedged": 1.0, "implied_by_effusion": 1.0,
        "denied": 0.0, "suppressed": 0.0, "absent": 0.0, "mentioned_only": 0.0}


def derived_targets(frame, table):
    """(targets, weights) arrays from the basis columns. no_text -> weight 0."""
    targets = np.zeros((len(frame), len(LABELS)), np.float32)
    weights = np.zeros_like(targets)
    for j, label in enumerate(LABELS):
        basis = frame[f"{label}__basis"].fillna("no_text")
        targets[:, j] = basis.map(table).fillna(0.0).to_numpy(np.float32)
        weights[:, j] = basis.isin(table.keys()).to_numpy(np.float32)
    return targets, weights


pool = INDEX[(INDEX["planes"] > 0) & ~INDEX[ID].isin(REAL_IDS)].merge(REPORT_LABELS, on=ID)
pool = pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
n_valid = int(len(pool) * VALID_FRACTION)
valid_derived, train_rows = pool.iloc[:n_valid], pool.iloc[n_valid:]
real_rows = INDEX[INDEX[ID].isin(REAL_IDS)].merge(REAL[[ID] + LABELS], on=ID)

train_t, train_w = derived_targets(train_rows, SOFT)
valid_t, valid_w = derived_targets(valid_derived, HARD)
valid_t[valid_w == 0] = np.nan
real_t = real_rows[LABELS].to_numpy(np.float32)
print(f"train {len(train_rows)}   validate on derived {len(valid_derived)}"
      f"   validate on REAL {len(real_rows)}")


class Knees(Dataset):
    def __init__(self, frame, targets, weights):
        self.frame = frame.reset_index(drop=True)
        self.targets, self.weights = targets, weights
        self.images = self.images2 = None      # opened lazily, once per loader worker

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(IMAGES, mmap_mode="r")
        row = self.frame.iloc[i]
        volume = np.array(self.images[int(row["index"])])
        bits = int(row["planes"])
        if SECOND_SERIES:
            if self.images2 is None:
                self.images2 = np.load(IMAGES2, mmap_mode="r")
            volume = np.concatenate([volume, np.array(self.images2[int(row["index"])])])
            bits |= int(row["planes2"]) << 3
        if CANONICALISE_LATERALITY:
            # The primary series' side: both series image the same knee.
            volume = canonicalise(volume, row["laterality"])
        return (torch.from_numpy(volume), torch.from_numpy(plane_mask(bits, N_SLOTS)),
                torch.from_numpy(np.nan_to_num(self.targets[i])),
                torch.from_numpy(self.weights[i]))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU - enable a GPU")
use_amp = device.type == "cuda"


def loader(frame, targets, weights, shuffle):
    return DataLoader(Knees(frame, targets, weights), batch_size=BATCH, shuffle=shuffle,
                      num_workers=WORKERS, pin_memory=use_amp, drop_last=shuffle)


train_loader = loader(train_rows, train_t, train_w, True)
valid_loader = loader(valid_derived, valid_t, valid_w, False)
real_loader = loader(real_rows, real_t, np.ones_like(real_t), False)

try:
    model = KneeNet(len(LABELS), pretrained=PRETRAINED, n_slots=N_SLOTS, backbone=BACKBONE,
                    image_size=CONFIG["size"]).to(device)
except Exception as exc:
    raise RuntimeError(
        f"Could not build the {BACKBONE} backbone with its pretrained weights ({exc}). In Kaggle:"
        " Settings -> Internet -> On. (Only the TRAINING notebook needs internet.)") from exc
backbone_version = ""
if BACKBONE == "dinov2_small":
    import timm
    backbone_version = f" (timm {timm.__version__})"
print(f"backbone: {BACKBONE}{backbone_version}, {sum(p.numel() for p in model.encoder.parameters()) / 1e6:.1f}"
      f" million weights; learning rate {LR * BACKBONE_LR_SCALE[BACKBONE]:.0e} for it,"
      f" {LR:.0e} for the layers on top")

# The metric weighs all twelve findings equally, and rare ones are easy for a
# model to ignore. pos_weight pushes back, capped because these labels are
# noisy and a large weight would amplify the noise along with the signal.
positives = (train_t * train_w).sum(0)
negatives = ((1 - train_t) * train_w).sum(0)
pos_weight = torch.tensor(np.clip(negatives / np.maximum(positives, 1), 1.0, 10.0),
                          device=device)

encoder_ids = {id(p) for p in model.encoder.parameters()}
groups = [{"params": list(model.encoder.parameters()), "lr": LR * BACKBONE_LR_SCALE[BACKBONE]},
          {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": LR}]
optimiser = torch.optim.AdamW(groups, lr=LR, weight_decay=1e-4)
steps = max(1, EPOCHS * len(train_loader))
schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=[g["lr"] for g in groups],
                                               total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


@torch.no_grad()
def predict(data):
    model.eval()
    out = []
    for volume, mask, *_ in data:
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
    """Average over the findings that could be scored; NaN if none could.

    On a small trial run a finding often has only positives or only negatives
    in the validation set, and AUC is undefined for it. That is expected, not
    a bug, so it is skipped rather than allowed to crash or warn.
    """
    scored = per_label[~np.isnan(per_label)]
    return float(scored.mean()) if len(scored) else float("nan")


# -----------------------------------------------------------------------------
# TRAIN
#
# Two validation scores every epoch, and they answer different questions:
#
#   derived  "is the model learning?"   ~430 studies, noisy report-derived labels
#   REAL     "is it actually right?"     58 studies, real labels
#
# The best checkpoint is chosen on DERIVED, never on REAL. Choosing on the 58
# would tune the model to those 58 and turn the one honest measurement into
# another optimistic one.
# -----------------------------------------------------------------------------
best, started = None, time.time()
history = []
for epoch in range(EPOCHS):
    model.train()
    epoch_start, total = time.time(), 0.0
    for volume, mask, target, weight in train_loader:
        volume, mask = volume.to(device), mask.to(device)
        target, weight = target.to(device), weight.to(device)
        # Brightness jitter: 16 sites, 16 scanners, 16 ideas of "normal" contrast.
        volume = (volume.float() * torch.empty(len(volume), 1, 1, 1, 1, device=device)
                  .uniform_(0.85, 1.15)).clamp_(0, 255)
        # MICRO_BATCH studies at a time through the GPU, gradients added up, one
        # optimiser step per BATCH. Each part's loss is divided by the WHOLE
        # batch's weight, so the parts sum to exactly the full-batch loss.
        optimiser.zero_grad(set_to_none=True)
        denominator = weight.sum().clamp(min=1)
        loss_value = 0.0
        for part in range(0, len(volume), MICRO_BATCH):
            piece = slice(part, part + MICRO_BATCH)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(volume[piece], mask[piece])
            loss = F.binary_cross_entropy_with_logits(logits.float(), target[piece],
                                                      pos_weight=pos_weight, reduction="none")
            loss = (loss * weight[piece]).sum() / denominator
            scaler.scale(loss).backward()
            loss_value += loss.item()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimiser)
        scaler.update()
        schedule.step()
        total += loss_value

    derived_auc = mean_auc(aucs(valid_t, predict(valid_loader)))
    real_per_label = aucs(real_t, predict(real_loader))
    real_auc = mean_auc(real_per_label)
    history.append((epoch, total / max(1, len(train_loader)), derived_auc, real_auc))
    marker = ""
    # An unscorable epoch (NaN, trial runs only) ranks below any real score,
    # but the first epoch is always saved so there is a checkpoint to submit.
    current = derived_auc if derived_auc == derived_auc else -np.inf
    if best is None or current > best:
        best, marker = current, "  <- best so far, saved"
        torch.save({"model": model.state_dict(), "labels": LABELS,
                    "n_slices": CONFIG["n_slices"], "size": CONFIG["size"],
                    "crop_mm": CONFIG.get("crop_mm"), "crop_centre": CONFIG.get("crop_centre", "knee"),
                    "use_geometry": CONFIG.get("use_geometry", False),
                    "n_slots": N_SLOTS, "second_series": SECOND_SERIES, "backbone": BACKBONE,
                    "canonicalise_laterality": CANONICALISE_LATERALITY,
                    "arch": f"{BACKBONE}-attention-v1", "epoch": epoch,
                    "derived_auc": derived_auc, "real_auc": real_auc,
                    "real_auc_per_label": real_per_label.tolist(),
                    "script_version": SCRIPT_VERSION}, WORKING / "knee_model_best.pt")
    minutes = (time.time() - epoch_start) / 60
    print(f"epoch {epoch:2d}  loss {history[-1][1]:.4f}  derived AUC {derived_auc:.3f}"
          f"  REAL AUC {real_auc:.3f}  ({minutes:.1f} min){marker}")

    elapsed = (time.time() - started) / 60
    if elapsed + minutes * 1.2 > TIME_BUDGET_MIN:
        print(f"stopping: another epoch would pass the {TIME_BUDGET_MIN}-minute budget")
        break

# =============================================================================
# REPORT
# =============================================================================
saved = torch.load(WORKING / "knee_model_best.pt", map_location="cpu", weights_only=False)
print("\n" + "=" * 70)
print(f"  BEST EPOCH {saved['epoch']}   derived AUC {saved['derived_auc']:.3f}"
      f"   REAL AUC {saved['real_auc']:.3f}")
print("=" * 70)
print("  Per finding, on the 58 real labels (the honest number):")
for label, value in zip(LABELS, saved["real_auc_per_label"]):
    bar = "#" * int(max(0.0, value - 0.5) * 40) if value == value else ""
    shown = "  n/a" if value != value else f"{value:.3f}"
    print(f"    {label:18} {shown}  {bar}")
print("""
  How to read these: 0.5 is a coin flip, 1.0 is perfect ranking. The
  competition score is the average of these twelve on the hidden test set.
  With only 58 studies each number moves a lot between runs - look at the
  overall pattern, not the third decimal place.

Next: Save Version -> Save & Run All so knee_model_best.pt is kept, then
attach this notebook to make_submission.py.
""")
