# ==============================================================================
# FILE: train_ecd_cpu.py
# Local VS Code Training Script (CPU Runtime & Local Dataset Storage)
# ==============================================================================

import os
import gc
import glob
import yaml
import shutil
import random
import zipfile
import subprocess
import urllib.request
import cv2
import numpy as np
from scipy.fftpack import dct
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score

# Strictly block Hugging Face Hub requests and telemetry
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ULTRALYTICS_SYNC"] = "False"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as tv_models
import timm
from ultralytics import YOLO

try:
    import rarfile
except ImportError:
    rarfile = None

# ==============================================================================
# 1. CPU RUNTIME & LOCAL DIRECTORY CONFIGURATION
# ==============================================================================
DEVICE = torch.device("cpu")
# Use physical CPU cores efficiently without freezing the laptop
CPU_THREADS = max(1, (os.cpu_count() or 4) - 1)
torch.set_num_threads(CPU_THREADS)

BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
LOCAL_ARCHIVE_DIR    = os.path.join(BASE_DIR, "dataset_archives")
EXTRACTED_ROOT_DIR   = os.path.join(BASE_DIR, "extracted_datasets")
PROCESSED_ROI_DIR    = os.path.join(BASE_DIR, "processed_rois_224")
YOLO_OBJECT_DIR      = os.path.join(BASE_DIR, "yolo_prohibited_objects")
PRETRAINED_CACHE_DIR = os.path.join(BASE_DIR, "pretrained_cache")
CHECKPOINT_DIR       = os.path.join(BASE_DIR, "trained_models")

for folder in [LOCAL_ARCHIVE_DIR, EXTRACTED_ROOT_DIR, PROCESSED_ROI_DIR,
               YOLO_OBJECT_DIR, PRETRAINED_CACHE_DIR, CHECKPOINT_DIR]:
    os.makedirs(folder, exist_ok=True)

def seed_everything(seed=2024):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def download_file_direct(url, dest_path):
    if not os.path.exists(dest_path):
        print(f"  [Direct Download] Fetching {os.path.basename(dest_path)}...")
        urllib.request.urlretrieve(url, dest_path)
    else:
        print(f"  [Local Cache] Using cached weights: {dest_path}")
    return dest_path

# ==============================================================================
# 2. LOCAL .ZIP & .RAR ARCHIVE EXTRACTOR
# ==============================================================================
ARCHIVE_KEYWORD_MAP = {
    "OEP_dataset": ["oep", "atoum", "online-exam-proctoring", "online_exam_proctoring"],
    "cp2-sgbvv": ["cp2-sgbvv", "cp2_sgbvv", "offline-exam-monitoring-4", "offline_exam_monitoring_4"],
    "fyp-terry-lee": ["fyp-terry-lee", "fyp_terry_lee", "terry-lee", "exam-monitoring-system-v2", "exam_monitoring_system_v2"],
    "exam-invigilation-support-system-p9xiw": ["p9xiw", "exam-invigilation", "exam_invigilation", "invigilation-support"],
    "thunderboltai": ["thunderboltai", "lsvum", "phone-detection", "phone_detection"],
    "proctorai2": ["proctorai2", "proctorai", "proctor-ai"]
}

def identify_canonical_dataset(archive_filename):
    lower_fname = os.path.basename(archive_filename).lower()
    for canonical_name, keywords in ARCHIVE_KEYWORD_MAP.items():
        if any(kw in lower_fname for kw in keywords):
            return canonical_name
    return os.path.splitext(os.path.basename(archive_filename))[0]

def extract_archive_file(archive_path, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    lower_path = archive_path.lower()

    if lower_path.endswith(".zip"):
        print(f"  [ZIP] Extracting {os.path.basename(archive_path)} -> {target_dir}")
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)

    elif lower_path.endswith(".rar"):
        print(f"  [RAR] Extracting {os.path.basename(archive_path)} -> {target_dir}")
        extracted = False
        if rarfile is not None:
            try:
                with rarfile.RarFile(archive_path, "r") as rf:
                    rf.extractall(target_dir)
                extracted = True
            except Exception:
                pass
        if not extracted:
            try:
                import patoolib
                patoolib.extract_archive(archive_path, outdir=target_dir, verbosity=-1)
                extracted = True
            except Exception:
                # Fallback to 7z or unrar on system PATH
                for cmd in [["unrar", "x", "-o+", "-y", archive_path, target_dir],
                            ["7z", "x", "-y", archive_path, f"-o{target_dir}"]]:
                    try:
                        subprocess.run(cmd, check=True)
                        extracted = True
                        break
                    except Exception:
                        continue
        if not extracted:
            print(f"  [WARNING] Could not extract {archive_path}. Install 7-Zip/WinRAR or unzip manually into {target_dir}.")

def extract_all_local_archives(archive_dir, local_extract_root):
    archive_files = []
    for ext in ("*.zip", "*.ZIP", "*.rar", "*.RAR"):
        archive_files.extend(glob.glob(os.path.join(archive_dir, "**", ext), recursive=True))

    archive_files = sorted(set(archive_files))
    if len(archive_files) == 0:
        print(f"[Info] No .zip/.rar archives found in {archive_dir}. Checking {local_extract_root} for pre-extracted folders...")
        return

    print(f"Found {len(archive_files)} archive(s) in {archive_dir}:")
    for arch_path in archive_files:
        canonical_name = identify_canonical_dataset(arch_path)
        dest_folder = os.path.join(local_extract_root, canonical_name)
        if not os.path.exists(dest_folder) or len(os.listdir(dest_folder)) == 0:
            extract_archive_file(arch_path, dest_folder)
        else:
            print(f"  [Skip] {canonical_name} already extracted in {dest_folder}")

# ==============================================================================
# 3. LABEL HARMONIZATION, PHA FILTERING & YOLOv8n ROI AUTO-CROPPING
# ==============================================================================
LABEL_HARMONIZATION_MAP = {
    "cheating": 1, "Cheating": 1, "mobile": 1, "Mobile": 1,
    "phone": 1, "cheating-paper": 1, "head-up": 1, "using_phone": 1,
    "gaze_aversion_left": 1, "gaze_aversion_right": 1, "turning_around": 1,
    "abnormal_hand_activity": 1,
    "normal": 0, "Normal": 0, "hand-normalmove": 0, "Hand-Normalmove": 0,
    "not cheating": 0, "Not Cheating": 0, "not-cheating": 0,
    "no_cheating": 0, "no cheating": 0, "non-cheating": 0,
    "Non-Cheating": 0, "person": 0, "head-down": 0, "normal_writing": 0
}

PROHIBITED_OBJECT_MAP = {
    "phone": 0, "Mobile": 0, "mobile": 0,
    "cheating-paper": 1, "note": 1
}

def harmonize_label(raw_label_name):
    clean_name = str(raw_label_name).strip()
    if clean_name in LABEL_HARMONIZATION_MAP:
        return LABEL_HARMONIZATION_MAP[clean_name]
    lower_name = clean_name.lower()
    if lower_name in LABEL_HARMONIZATION_MAP:
        return LABEL_HARMONIZATION_MAP[lower_name]
    if "not" in lower_name or "non" in lower_name or "normal" in lower_name:
        return 0
    if "cheat" in lower_name or "phone" in lower_name or "mobile" in lower_name:
        return 1
    return None

def compute_pha_hash(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct_coeff = dct(dct(np.float32(resized), axis=0), axis=1)
    low_freq = dct_coeff[:8, :8]
    avg_val = np.mean(low_freq)
    return (low_freq > avg_val).flatten()

def is_redundant_frame(curr_hash, prev_hash, threshold=0.60):
    if prev_hash is None:
        return False
    similarity = np.sum(curr_hash == prev_hash) / 64.0
    return similarity > threshold

class LocalDatasetCurator:
    def __init__(self, extracted_root, roi_out_dir, yolo_out_dir, person_detector):
        self.extracted_root = extracted_root
        self.roi_out_dir = roi_out_dir
        self.yolo_out_dir = yolo_out_dir
        self.person_detector = person_detector
        self.roi_records = []
        self.counter = 0

        for split in ["train", "val", "test"]:
            os.makedirs(os.path.join(yolo_out_dir, "images", split), exist_ok=True)
            os.makedirs(os.path.join(yolo_out_dir, "labels", split), exist_ok=True)

    def crop_person_rois(self, img_bgr, min_size=32):
        h, w = img_bgr.shape[:2]
        if h < min_size or w < min_size:
            return []
        results = self.person_detector.predict(img_bgr, classes=[0], conf=0.25, device="cpu", verbose=False)
        crops = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if (x2 - x1) >= min_size and (y2 - y1) >= min_size:
                    crops.append(cv2.resize(img_bgr[y1:y2, x1:x2], (224, 224)))
        if len(crops) == 0 and h >= min_size and w >= min_size:
            crops.append(cv2.resize(img_bgr, (224, 224)))
        return crops

    def _save_roi(self, roi_bgr, binary_label, dataset_name):
        self.counter += 1
        class_folder = os.path.join(self.roi_out_dir, str(binary_label))
        os.makedirs(class_folder, exist_ok=True)
        fname = f"{dataset_name}_{self.counter:07d}.jpg"
        fpath = os.path.join(class_folder, fname)
        cv2.imwrite(fpath, roi_bgr)
        self.roi_records.append((fpath, binary_label, dataset_name))

    def process_oep_videos(self, folder_name="OEP_dataset", sample_interval_sec=1.0):
        oep_path = os.path.join(self.extracted_root, folder_name)
        if not os.path.exists(oep_path):
            print(f"[Skip] Folder not found: {oep_path}")
            return

        print(f"[Routing] {folder_name} -> Video Temporal Extraction + PHA (>60%) + 224x224 Cropping...")
        video_files = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.wmv"):
            video_files.extend(glob.glob(os.path.join(oep_path, "**", ext), recursive=True))

        for vfile in video_files:
            parent_name = os.path.basename(os.path.dirname(vfile))
            binary_label = harmonize_label(parent_name)
            if binary_label is None:
                binary_label = harmonize_label(os.path.basename(vfile))
            if binary_label is None:
                binary_label = 1 if "cheat" in vfile.lower() else 0

            cap = cv2.VideoCapture(vfile)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_step = max(1, int(fps * sample_interval_sec))
            prev_hash = None
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_step == 0:
                    curr_hash = compute_pha_hash(frame)
                    if not is_redundant_frame(curr_hash, prev_hash, threshold=0.60):
                        prev_hash = curr_hash
                        for roi in self.crop_person_rois(frame):
                            self._save_roi(roi, binary_label, folder_name)
                frame_idx += 1
            cap.release()

        self.process_roboflow_folder(folder_name, route_to_behavior=True, route_to_yolo_obj=False)

    def process_roboflow_folder(self, folder_name, route_to_behavior=True, route_to_yolo_obj=False):
        ds_path = os.path.join(self.extracted_root, folder_name)
        if not os.path.exists(ds_path):
            print(f"[Skip] Folder not found: {ds_path}")
            return

        print(f"[Routing] {folder_name} (Behavior_ROIs={route_to_behavior}, Prohibited_Object_YOLO={route_to_yolo_obj})...")
        yaml_files = glob.glob(os.path.join(ds_path, "**", "data.yaml"), recursive=True)

        if len(yaml_files) > 0:
            with open(yaml_files[0], "r", encoding="utf-8") as f:
                data_cfg = yaml.safe_load(f)
            class_names = data_cfg.get("names", [])
            if isinstance(class_names, dict):
                class_names = [class_names[k] for k in sorted(class_names.keys())]

            img_files = []
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                img_files.extend(glob.glob(os.path.join(ds_path, "**", ext), recursive=True))

            for img_path in img_files:
                norm_img_path = img_path.replace("\\", "/")
                if "/images/" in norm_img_path:
                    label_path = norm_img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                    label_path = os.path.normpath(label_path)
                else:
                    label_path = os.path.splitext(img_path)[0] + ".txt"
                if not os.path.exists(label_path):
                    continue

                img = cv2.imread(img_path)
                if img is None or img.shape[0] < 32 or img.shape[1] < 32:
                    continue
                h, w = img.shape[:2]

                with open(label_path, "r", encoding="utf-8") as lf:
                    lines = [line.strip().split() for line in lf.readlines() if len(line.strip().split()) >= 5]

                yolo_obj_lines = []
                for parts in lines:
                    cls_id = int(parts[0])
                    if cls_id >= len(class_names):
                        continue
                    raw_name = class_names[cls_id]
                    xc, yc, bw, bh = map(float, parts[1:5])

                    if route_to_yolo_obj and raw_name in PROHIBITED_OBJECT_MAP:
                        new_cls = PROHIBITED_OBJECT_MAP[raw_name]
                        yolo_obj_lines.append(f"{new_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                    if route_to_behavior:
                        mapped_id = harmonize_label(raw_name)
                        if mapped_id is not None:
                            x1 = max(0, int((xc - bw / 2) * w))
                            y1 = max(0, int((yc - bh / 2) * h))
                            x2 = min(w, int((xc + bw / 2) * w))
                            y2 = min(h, int((yc + bh / 2) * h))
                            if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                                roi = cv2.resize(img[y1:y2, x1:x2], (224, 224))
                                self._save_roi(roi, mapped_id, folder_name)

                if route_to_yolo_obj and len(yolo_obj_lines) > 0:
                    rnd = random.random()
                    split = "train" if rnd < 0.8 else ("val" if rnd < 0.9 else "test")
                    base_name = f"{folder_name}_{os.path.basename(img_path)}"
                    img_640 = cv2.resize(img, (640, 640))
                    cv2.imwrite(os.path.join(self.yolo_out_dir, "images", split, base_name), img_640)
                    lbl_name = base_name.rsplit(".", 1)[0] + ".txt"
                    with open(os.path.join(self.yolo_out_dir, "labels", split, lbl_name), "w", encoding="utf-8") as out_f:
                        out_f.write("\n".join(yolo_obj_lines) + "\n")
        else:
            for root, _, files in os.walk(ds_path):
                folder_label = os.path.basename(root)
                mapped_id = harmonize_label(folder_label)
                if mapped_id is None:
                    continue
                for file in files:
                    if file.lower().endswith((".jpg", ".jpeg", ".png")):
                        img = cv2.imread(os.path.join(root, file))
                        if img is None or img.shape[0] < 32 or img.shape[1] < 32:
                            continue
                        for roi in self.crop_person_rois(img):
                            self._save_roi(roi, mapped_id, folder_name)

# ==============================================================================
# 4. STAGE 4 ARCHITECTURE: REXNET-150 CS-SCL WITH OVERLAP (ZERO HF HUB)
# ==============================================================================
def build_hf_free_encoder(backbone_name="rexnet_150"):
    torch.hub.set_dir(PRETRAINED_CACHE_DIR)
    if backbone_name == "rexnet_150":
        try:
            encoder = timm.create_model("rexnet_150", pretrained=False, num_classes=0)
            rexnet_url = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-rexnet/rexnetv1_150-bd1a6aa8.pth"
            cached_pth = download_file_direct(
                rexnet_url, os.path.join(PRETRAINED_CACHE_DIR, "rexnetv1_150-bd1a6aa8.pth")
            )
            state_dict = torch.load(cached_pth, map_location="cpu")
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith("head.fc")}
            encoder.load_state_dict(state_dict, strict=False)
            return encoder, encoder.num_features
        except Exception as e:
            print(f"[Fallback] Direct GitHub download failed ({e}). Using torchvision EfficientNet-B0.")
            backbone_name = "efficientnet_b0"

    if backbone_name == "efficientnet_b0":
        base = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        feat_dim = base.classifier[1].in_features
        base.classifier = nn.Identity()
        return base, feat_dim
    elif backbone_name == "resnet18":
        base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        feat_dim = base.fc.in_features
        base.fc = nn.Identity()
        return base, feat_dim
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

class CSSCL_Overlap_Classifier(nn.Module):
    def __init__(self, backbone_name="rexnet_150", num_classes=2, dp=256, dc=192, overlap=28):
        super().__init__()
        self.encoder, feat_dim = build_hf_free_encoder(backbone_name)
        self.dc = dc
        self.style_start = dc - overlap  # Index 164 (165th entry)

        self.proj_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, dp)
        )
        self.classifier = nn.Linear(dc, num_classes)

    def forward_contrastive(self, x):
        feat = self.encoder(x)
        if feat.ndim > 2:
            feat = torch.flatten(feat, 1)
        z = F.normalize(self.proj_head(feat), dim=1)
        c = F.normalize(z[:, :self.dc], dim=1)
        s = F.normalize(z[:, self.style_start:], dim=1)
        return c, s

    def forward(self, x):
        feat = self.encoder(x)
        if feat.ndim > 2:
            feat = torch.flatten(feat, 1)
        z = F.normalize(self.proj_head(feat), dim=1)
        c = F.normalize(z[:, :self.dc], dim=1)
        return self.classifier(c), c

class CSSCLWithOverlapLoss(nn.Module):
    def __init__(self, tau=0.07, alpha=0.005, beta=0.005):
        super().__init__()
        self.tau = tau
        self.alpha = alpha
        self.beta = beta

    def forward(self, c_all, s_all, labels):
        labels = labels.contiguous().view(-1, 1)
        mask_pos = torch.eq(labels, labels.T).float()
        logits_mask = torch.scatter(
            torch.ones_like(mask_pos), 1,
            torch.arange(labels.size(0)).view(-1, 1), 0
        )
        mask_pos = mask_pos * logits_mask

        sim_c = torch.div(torch.matmul(c_all, c_all.T), self.tau)
        sim_c_max, _ = torch.max(sim_c, dim=1, keepdim=True)
        logits_c = sim_c - sim_c_max.detach()
        exp_c = torch.exp(logits_c) * logits_mask
        log_prob_c = logits_c - torch.log(exp_c.sum(1, keepdim=True) + 1e-6)
        mean_log_pos_c = (mask_pos * log_prob_c).sum(1) / (mask_pos.sum(1) + 1e-6)
        loss_common = -mean_log_pos_c.mean()

        sim_s = torch.matmul(s_all, s_all.T)
        term_alpha = (mask_pos * sim_s).sum() / (mask_pos.sum() + 1e-6)
        dist_s = torch.cdist(s_all, s_all, p=2)
        term_beta = -(mask_pos * dist_s).sum() / (mask_pos.sum() + 1e-6)

        return loss_common + self.alpha * term_alpha + self.beta * term_beta

contrastive_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

table4_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class MultiViewDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        fpath, label, _ = self.records[idx]
        img = cv2.cvtColor(cv2.imread(fpath), cv2.COLOR_BGR2RGB)
        return self.transform(img), self.transform(img), torch.tensor(label, dtype=torch.long)

class StandardROIDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        fpath, label, _ = self.records[idx]
        img = cv2.cvtColor(cv2.imread(fpath), cv2.COLOR_BGR2RGB)
        return self.transform(img), torch.tensor(label, dtype=torch.long)

# ==============================================================================
# 5. MAIN EXECUTION BLOCK FOR VS CODE (CPU MEMORY SAFE)
# ==============================================================================
if __name__ == "__main__":
    seed_everything(2024)
    print(f"Running in VS Code on device: {DEVICE} (Threads: {CPU_THREADS})")

    # Step 1: Extract local .zip and .rar archives
    extract_all_local_archives(LOCAL_ARCHIVE_DIR, EXTRACTED_ROOT_DIR)

    # Step 2: Download YOLOv8n directly from GitHub Release for ROI Auto-Cropping
    yolov8n_pt = download_file_direct(
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
        os.path.join(PRETRAINED_CACHE_DIR, "yolov8n.pt")
    )
    person_cropper = YOLO(yolov8n_pt)

    # Step 3: Process and route the 6 datasets
    curator = LocalDatasetCurator(EXTRACTED_ROOT_DIR, PROCESSED_ROI_DIR, YOLO_OBJECT_DIR, person_cropper)
    curator.process_oep_videos("OEP_dataset", sample_interval_sec=1.0)
    curator.process_roboflow_folder("cp2-sgbvv", route_to_behavior=True, route_to_yolo_obj=True)
    curator.process_roboflow_folder("fyp-terry-lee", route_to_behavior=True, route_to_yolo_obj=True)
    curator.process_roboflow_folder("exam-invigilation-support-system-p9xiw", route_to_behavior=True, route_to_yolo_obj=False)
    curator.process_roboflow_folder("thunderboltai", route_to_behavior=False, route_to_yolo_obj=True)
    curator.process_roboflow_folder("proctorai2", route_to_behavior=True, route_to_yolo_obj=False)

    # Free YOLO person cropper from CPU RAM before training
    del person_cropper
    gc.collect()

    # Step 4: Train Stage 2B Prohibited Object Detector on CPU
    yolo_yaml_path = os.path.join(YOLO_OBJECT_DIR, "prohibited_objects.yaml")
    with open(yolo_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump({
            "path": YOLO_OBJECT_DIR,
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 2,
            "names": ["phone", "cheating-paper"]
        }, f)

    train_obj_imgs = glob.glob(os.path.join(YOLO_OBJECT_DIR, "images", "train", "*.*"))
    if len(train_obj_imgs) > 0:
        print(f"\n--- Training Stage 2B Prohibited Object Detector on CPU ({len(train_obj_imgs)} images) ---")
        yolov8s_pt = download_file_direct(
            "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
            os.path.join(PRETRAINED_CACHE_DIR, "yolov8s.pt")
        )
        yolo_prohibited = YOLO(yolov8s_pt)
        # CPU-optimized batch=8, workers=0 to prevent Windows RAM spikes
        yolo_prohibited.train(
            data=yolo_yaml_path,
            epochs=25,
            imgsz=640,
            batch=8,
            workers=0,
            device="cpu",
            optimizer="SGD",
            lr0=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            seed=2024,
            project=os.path.join(BASE_DIR, "ECD_Stage2B"),
            name="yolov8_prohibited"
        )
        best_yolo = os.path.join(BASE_DIR, "ECD_Stage2B", "yolov8_prohibited", "weights", "best.pt")
        if os.path.exists(best_yolo):
            shutil.copy(best_yolo, os.path.join(CHECKPOINT_DIR, "yolov8_prohibited_best.pt"))
        del yolo_prohibited
        gc.collect()

    # Step 5: Train Stage 4 RexNet-150 CS-SCL with Overlap on CPU (80-10-10 Split)
    SELECTED_BACKBONE = "rexnet_150"
    model_save_path = os.path.join(CHECKPOINT_DIR, "rexnet150_csscl_best.pth")

    model = CSSCL_Overlap_Classifier(
        backbone_name=SELECTED_BACKBONE, num_classes=2, dp=256, dc=192, overlap=28
    ).to(DEVICE)

    if len(curator.roi_records) >= 10:
        labels_list = [r[1] for r in curator.roi_records]
        train_rec, temp_rec = train_test_split(
            curator.roi_records, test_size=0.20, random_state=2024, stratify=labels_list
        )
        temp_labels = [r[1] for r in temp_rec]
        val_rec, test_rec = train_test_split(
            temp_rec, test_size=0.50, random_state=2024, stratify=temp_labels
        )
        print(f"\nDataset Split (80-10-10) -> Train: {len(train_rec)} | Val: {len(val_rec)} | Test: {len(test_rec)}")

        # num_workers=0 and pin_memory=False keep CPU RAM usage low and stable in VS Code
        contrastive_loader = DataLoader(
            MultiViewDataset(train_rec, contrastive_transform),
            batch_size=16, shuffle=True, drop_last=True, num_workers=0, pin_memory=False
        )
        train_loader = DataLoader(
            StandardROIDataset(train_rec, table4_transform),
            batch_size=16, shuffle=True, num_workers=0, pin_memory=False
        )
        val_loader = DataLoader(
            StandardROIDataset(val_rec, table4_transform),
            batch_size=16, shuffle=False, num_workers=0, pin_memory=False
        )
        test_loader = DataLoader(
            StandardROIDataset(test_rec, table4_transform),
            batch_size=16, shuffle=False, num_workers=0, pin_memory=False
        )

        print(f"\n--- Starting Stage 4.1: CS-SCL Feature Disentanglement on CPU ---")
        csscl_criterion = CSSCLWithOverlapLoss(tau=0.07, alpha=0.005, beta=0.005)
        opt_s1 = torch.optim.Adam(
            list(model.encoder.parameters()) + list(model.proj_head.parameters()),
            lr=3e-4, betas=(0.9, 0.999), weight_decay=0
        )
        for epoch in range(1, 6):
            model.train()
            s1_loss = 0.0
            for v1, v2, y in contrastive_loader:
                opt_s1.zero_grad()
                c1, s1 = model.forward_contrastive(v1)
                c2, s2 = model.forward_contrastive(v2)
                loss = csscl_criterion(torch.cat([c1, c2], dim=0), torch.cat([s1, s2], dim=0), torch.cat([y, y], dim=0))
                loss.backward()
                opt_s1.step()
                s1_loss += loss.item()
            gc.collect()
            print(f"[Stage 4.1] Epoch {epoch}/5 - CS-SCL Loss: {s1_loss/max(1, len(contrastive_loader)):.4f}")

        print("\n--- Starting Stage 4.2: Classifier Training on Common Field (10 Epochs, Table IV) ---")
        for param in model.encoder.parameters():
            param.requires_grad = False
        for param in model.proj_head.parameters():
            param.requires_grad = False

        ce_criterion = nn.CrossEntropyLoss()
        opt_s2 = torch.optim.Adam(model.classifier.parameters(), lr=3e-4, betas=(0.9, 0.999), weight_decay=0)

        best_val_f1 = 0.0
        for epoch in range(1, 11):
            model.train()
            tr_loss, tr_preds, tr_targets = 0.0, [], []
            for imgs, labels in train_loader:
                opt_s2.zero_grad()
                logits, _ = model(imgs)
                loss = ce_criterion(logits, labels)
                loss.backward()
                opt_s2.step()
                tr_loss += loss.item() * imgs.size(0)
                tr_preds.extend(logits.argmax(dim=1).numpy())
                tr_targets.extend(labels.numpy())

            model.eval()
            val_loss, val_preds, val_targets = 0.0, [], []
            with torch.no_grad():
                for imgs, labels in val_loader:
                    logits, _ = model(imgs)
                    loss = ce_criterion(logits, labels)
                    val_loss += loss.item() * imgs.size(0)
                    val_preds.extend(logits.argmax(dim=1).numpy())
                    val_targets.extend(labels.numpy())

            tr_f1  = f1_score(tr_targets, tr_preds, average="macro", zero_division=0)
            val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
            print(f"Epoch [{epoch:02d}/10] Train Loss: {tr_loss/len(train_rec):.4f} (F1: {tr_f1:.4f}) | Val Loss: {val_loss/len(val_rec):.4f} (F1: {val_f1:.4f})")

            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                torch.save(model.state_dict(), model_save_path)
            gc.collect()

        # Final Test Set Evaluation
        model.load_state_dict(torch.load(model_save_path, map_location="cpu"))
        model.eval()
        test_preds, test_targets = [], []
        with torch.no_grad():
            for imgs, labels in test_loader:
                logits, _ = model(imgs)
                test_preds.extend(logits.argmax(dim=1).numpy())
                test_targets.extend(labels.numpy())

        print("\n=== Unseen Test Set Evaluation Report ===")
        print(f"Overall Test Accuracy: {accuracy_score(test_targets, test_preds)*100:.2f}%")
        print(classification_report(test_targets, test_preds, target_names=["not_cheating (0)", "cheating (1)"]))
    else:
        # Save initialized weights so live camera testing works immediately even before full dataset training
        torch.save(model.state_dict(), model_save_path)
        print(f"[Info] Saved initial checkpoint to {model_save_path}. Populate {LOCAL_ARCHIVE_DIR} to run full training.")