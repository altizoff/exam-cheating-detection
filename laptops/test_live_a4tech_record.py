# ==============================================================================
# FILE: test_live_a4tech_record.py
# GitHub-Portable Live A4Tech FHD 1080P Surveillance & Research Data Recorder
# Features:
#   - Auto-downloads trained weights from your GitHub Release if missing locally
#   - Zero Hugging Face Hub requests (HF_HUB_OFFLINE=1)
#   - Per-student baseline Yaw calibration + corroborated 5s multi-modal fusion
#   - Dual video recording (raw + annotated), telemetry CSV, alert CSV & snapshots
# ==============================================================================

import os
import sys
import csv
import time
import math
import shutil
import argparse
import traceback
import urllib.request
from datetime import datetime
from collections import deque

# Strictly block Hugging Face Hub requests and telemetry
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ULTRALYTICS_SYNC"] = "False"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import torchvision.models as tv_models
import timm
from ultralytics import YOLO

try:
    import mediapipe as mp
    HAS_MEDIAPIPE_FACEMESH = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    mp = None
    HAS_MEDIAPIPE_FACEMESH = False

# ==============================================================================
# 1. DEFAULT CONFIGURATION (UPDATE DEFAULT_GITHUB_REPO WITH YOUR GITHUB HANDLE)
# ==============================================================================
DEFAULT_GITHUB_REPO  = "altizoff/exam-cheating-detection"
DEFAULT_RELEASE_TAG  = "v1.0.0"

DEVICE = torch.device("cpu")
CPU_THREADS = max(1, (os.cpu_count() or 4) - 1)
torch.set_num_threads(CPU_THREADS)

BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
PRETRAINED_CACHE_DIR = os.path.join(BASE_DIR, "pretrained_cache")
CHECKPOINT_DIR       = os.path.join(BASE_DIR, "trained_models")
RUNS_ROOT_DIR        = os.path.join(BASE_DIR, "surveillance_runs")

for folder in [PRETRAINED_CACHE_DIR, CHECKPOINT_DIR, RUNS_ROOT_DIR]:
    os.makedirs(folder, exist_ok=True)

table4_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")

def download_file_safe(url, dest_path, required=True):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 100_000:
        print(f"  [Local Cache] Ready: {os.path.basename(dest_path)}")
        return dest_path
    try:
        print(f"  [Downloading] {os.path.basename(dest_path)} from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp, open(dest_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        print(f"  [OK] Cached to {dest_path}")
        return dest_path
    except Exception as e:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        if required:
            raise RuntimeError(f"Failed to download required file {os.path.basename(dest_path)}: {e}")
        print(f"  [WARN] Optional download skipped ({os.path.basename(dest_path)}): {e}")
        return None

def ensure_trained_weights(github_repo, release_tag):
    """
    Ensures trained Stage 2B (YOLOv8) and Stage 4 (RexNet-150 CS-SCL) checkpoints
    exist in trained_models/, auto-fetching them from GitHub Releases if missing.
    """
    release_base = f"https://github.com/{github_repo}/releases/download/{release_tag}"

    # 1. Stage 4 Behavior Classifier
    ckpt_target = os.path.join(CHECKPOINT_DIR, "rexnet150_csscl_best.pth")
    if not os.path.exists(ckpt_target) and "YOUR_GITHUB_USERNAME" not in github_repo:
        download_file_safe(f"{release_base}/rexnet150_csscl_best.pth", ckpt_target, required=False)

    # 2. Stage 2B Prohibited Object Detector
    obj_candidates = [
        os.path.join(CHECKPOINT_DIR, "yolov8_prohibited_best.pt"),
        os.path.join(BASE_DIR, "ECD_Stage2B", "yolov8_prohibited", "weights", "best.pt")
    ]
    obj_target = next((p for p in obj_candidates if os.path.exists(p)), None)
    if obj_target is None and "YOUR_GITHUB_USERNAME" not in github_repo:
        dl_obj = os.path.join(CHECKPOINT_DIR, "yolov8_prohibited_best.pt")
        obj_target = download_file_safe(f"{release_base}/yolov8_prohibited_best.pt", dl_obj, required=False)

    return ckpt_target, obj_target

# ==============================================================================
# 2. RESEARCH SESSION RECORDER
# ==============================================================================
class ResearchSessionRecorder:
    def __init__(self, runs_root, frame_w, frame_h, record_fps=8.0, session_tag="A4Tech_Exam"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(runs_root, f"{session_tag}_{ts}")
        self.snap_dir    = os.path.join(self.session_dir, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw_writer = cv2.VideoWriter(
            os.path.join(self.session_dir, "raw_video.mp4"), fourcc, record_fps, (frame_w, frame_h)
        )
        self.ann_writer = cv2.VideoWriter(
            os.path.join(self.session_dir, "annotated_video.mp4"), fourcc, record_fps, (frame_w, frame_h)
        )

        self.tel_file = open(os.path.join(self.session_dir, "telemetry_log.csv"), "w", newline="", encoding="utf-8")
        self.tel_writer = csv.writer(self.tel_file)
        self.tel_writer.writerow([
            "timestamp_iso", "elapsed_sec", "frame_id", "student_id",
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
            "has_prohibited_obj", "yaw_deg", "rel_yaw_deg", "pitch_deg",
            "gaze_flag", "pose_flag", "cnn_cheat_prob",
            "yolo_only_alert", "pose_gaze_only_alert", "cnn_only_alert",
            "fused_risk_level", "status_label",
            "det_ms", "pose_gaze_ms", "cnn_ms", "total_frame_ms", "fps"
        ])

        self.alert_file = open(os.path.join(self.session_dir, "alert_events.csv"), "w", newline="", encoding="utf-8")
        self.alert_writer = csv.writer(self.alert_file)
        self.alert_writer.writerow([
            "alert_id", "timestamp_iso", "elapsed_sec", "frame_id", "student_id",
            "bbox_coords", "risk_level", "triggering_logic",
            "yaw_deg", "cnn_cheat_prob", "has_prohibited_obj",
            "frame_snapshot_file", "roi_snapshot_file",
            "manual_ground_truth"
        ])

        self.alert_counter = 0
        self.last_alert_time = {}  # Keyed by (student_id, risk_level) so MEDIUM never blocks HIGH
        print(f"[Recorder] Saving session outputs to: {self.session_dir}")

    def write_videos(self, raw_frame, annotated_frame):
        self.raw_writer.write(raw_frame)
        self.ann_writer.write(annotated_frame)

    def log_telemetry(self, row):
        self.tel_writer.writerow(row)

    def maybe_log_alert(self, elapsed_sec, frame_id, student_id, bbox, risk_level,
                        trigger_logic, yaw_deg, cheat_prob, has_obj,
                        annotated_frame, roi_crop, cooldown_sec=5.0):
        if risk_level == "NORMAL":
            return
        key = (student_id, risk_level)
        last_t = self.last_alert_time.get(key, -999.0)
        if (elapsed_sec - last_t) < cooldown_sec:
            return

        self.last_alert_time[key] = elapsed_sec
        self.alert_counter += 1
        ts_iso = datetime.now().isoformat(timespec="milliseconds")

        frame_fname = f"alert_{self.alert_counter:04d}_id{student_id}_{risk_level}_frame.jpg"
        roi_fname   = f"alert_{self.alert_counter:04d}_id{student_id}_{risk_level}_roi224.jpg"
        cv2.imwrite(os.path.join(self.snap_dir, frame_fname), annotated_frame)
        cv2.imwrite(os.path.join(self.snap_dir, roi_fname), roi_crop)

        self.alert_writer.writerow([
            self.alert_counter, ts_iso, f"{elapsed_sec:.2f}", frame_id, student_id,
            f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}", risk_level, trigger_logic,
            f"{yaw_deg:.2f}", f"{cheat_prob:.4f}", int(has_obj),
            frame_fname, roi_fname, ""
        ])
        self.alert_file.flush()

    def save_manual_snapshot(self, frame_id, raw_frame, annotated_frame):
        ts = datetime.now().strftime("%H%M%S")
        cv2.imwrite(os.path.join(self.snap_dir, f"manual_{ts}_f{frame_id}_raw.jpg"), raw_frame)
        cv2.imwrite(os.path.join(self.snap_dir, f"manual_{ts}_f{frame_id}_annotated.jpg"), annotated_frame)
        print(f"  [Snapshot] Saved manual qualitative figure at frame {frame_id}.")

    def close(self):
        self.raw_writer.release()
        self.ann_writer.release()
        self.tel_file.flush()
        self.tel_file.close()
        self.alert_file.flush()
        self.alert_file.close()
        print(f"\n[Recorder] Session finalized cleanly: {self.session_dir}")

# ==============================================================================
# 3. CAMERA, MODELS & CALIBRATED STAGE 3-5 MODULES
# ==============================================================================
def auto_open_a4tech_camera(preferred_index=0, max_index=4):
    indices = [preferred_index] + [i for i in range(max_index) if i != preferred_index]
    backends = (
        [("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_MSMF", cv2.CAP_MSMF), ("CAP_ANY", cv2.CAP_ANY)]
        if os.name == "nt" else [("CAP_ANY", cv2.CAP_ANY)]
    )
    for idx in indices:
        for b_name, backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ret, test_frame = cap.read()
            if not ret or test_frame is None or test_frame.size == 0:
                cap.release()
                cap = cv2.VideoCapture(idx, backend)
                ret, test_frame = cap.read()
            if ret and test_frame is not None and test_frame.size > 0:
                h, w = test_frame.shape[:2]
                print(f"[OK] Opened Camera {idx} via {b_name} at {w}x{h}.")
                return cap, idx, w, h
            cap.release()
    raise RuntimeError("No working camera found on indices 0-3.")

class CSSCL_Overlap_Classifier(nn.Module):
    def __init__(self, backbone_name="rexnet_150", num_classes=2, dp=256, dc=192, overlap=28):
        super().__init__()
        if backbone_name == "rexnet_150":
            self.encoder = timm.create_model("rexnet_150", pretrained=False, num_classes=0)
            feat_dim = self.encoder.num_features
        elif backbone_name == "efficientnet_b0":
            base = tv_models.efficientnet_b0(weights=None)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.encoder = base
        else:
            base = tv_models.resnet18(weights=None)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base

        self.dc = dc
        self.style_start = dc - overlap
        self.proj_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, dp)
        )
        self.classifier = nn.Linear(dc, num_classes)

    def forward(self, x):
        feat = self.encoder(x)
        if feat.ndim > 2:
            feat = torch.flatten(feat, 1)
        z = F.normalize(self.proj_head(feat), dim=1)
        c = F.normalize(z[:, :self.dc], dim=1)
        return self.classifier(c), c

def load_trained_behavior_model(ckpt_path):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Trained classifier checkpoint not found at:\n  {ckpt_path}\n"
            "Copy 'rexnet150_csscl_best.pth' into trained_models/ or configure --github-repo."
        )
    raw_ckpt = safe_torch_load(ckpt_path)
    state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    keys = list(state_dict.keys())
    if any(k.startswith("encoder.features.0.0.weight") for k in keys) and any("block" in k for k in keys):
        backbone_name = "efficientnet_b0"
    elif any(k.startswith("encoder.layer1.") for k in keys):
        backbone_name = "resnet18"
    else:
        backbone_name = "rexnet_150"
    model = CSSCL_Overlap_Classifier(backbone_name=backbone_name).to(DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[OK] Loaded trained CS-SCL model ({backbone_name}) from: {ckpt_path}")
    return model

class CalibratedBiometricAndPoseCPU:
    """
    Stage 3A & 3B with per-student neutral head-pose baseline calibration
    (prevents perspective bias for students seated on left/right rows).
    """
    def __init__(self, pose_weights_path=None, yaw_threshold=30.0):
        self.face_mesh = None
        if HAS_MEDIAPIPE_FACEMESH:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.4, min_tracking_confidence=0.4
            )
        self.pose_model = YOLO(pose_weights_path) if pose_weights_path else None
        self.yaw_threshold = yaw_threshold
        self.baseline_yaw_samples = {}
        self.baseline_yaw = {}

    def _update_relative_yaw(self, student_id, raw_yaw):
        if student_id not in self.baseline_yaw:
            samples = self.baseline_yaw_samples.setdefault(student_id, [])
            samples.append(raw_yaw)
            if len(samples) >= 10:
                self.baseline_yaw[student_id] = float(np.median(samples))
            return 0.0
        return raw_yaw - self.baseline_yaw[student_id]

    def analyze_roi(self, student_id, roi_bgr):
        raw_yaw, pitch_deg, pose_anomaly = 0.0, 0.0, False
        face_detected = False

        if self.face_mesh is not None:
            rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            res = self.face_mesh.process(rgb)
            if res.multi_face_landmarks:
                face_detected = True
                lm = res.multi_face_landmarks[0].landmark
                nose = np.array([lm[1].x, lm[1].y])
                left_eye = np.array([lm[33].x, lm[33].y])
                right_eye = np.array([lm[263].x, lm[263].y])
                eye_center = (left_eye + right_eye) / 2.0
                d_eye = np.linalg.norm(right_eye - left_eye) + 1e-6
                raw_yaw = math.degrees(math.atan2(nose[0] - eye_center[0], d_eye)) * 2.2
                pitch_deg = math.degrees(math.atan2(nose[1] - eye_center[1], d_eye)) * 2.0

        if self.pose_model is not None:
            pose_res = self.pose_model.predict(roi_bgr, conf=0.3, device="cpu", verbose=False)
            if len(pose_res) > 0 and pose_res[0].keypoints is not None and len(pose_res[0].keypoints.xy) > 0:
                kpts = pose_res[0].keypoints.xy[0].cpu().numpy()
                if kpts.shape[0] >= 11:
                    l_sh, r_sh = kpts[5], kpts[6]
                    shoulder_slope = abs(l_sh[1] - r_sh[1]) / (abs(l_sh[0] - r_sh[0]) + 1e-5)
                    # Flag pronounced torso twisting (>0.55) without penalizing normal desk writing
                    pose_anomaly = shoulder_slope > 0.55

                    if not face_detected and kpts[0][0] > 0 and kpts[1][0] > 0 and kpts[2][0] > 0:
                        face_detected = True
                        eye_center = (kpts[1] + kpts[2]) / 2.0
                        d_eye = np.linalg.norm(kpts[2] - kpts[1]) + 1e-6
                        raw_yaw = math.degrees(math.atan2(kpts[0][0] - eye_center[0], d_eye)) * 2.2

        rel_yaw = self._update_relative_yaw(student_id, raw_yaw) if face_detected else 0.0
        gaze_aversion = abs(rel_yaw) > self.yaw_threshold
        return raw_yaw, rel_yaw, pitch_deg, gaze_aversion, pose_anomaly

class CorroboratedFusionEngine:
    """
    Stage 5 Multi-Modal Contextual Fusion (5-Second Window):
    - Rule 1 (HIGH_RISK)  : Prohibited Object + Corroborated CNN/Pose/Gaze anomaly
    - Rule 2 (MEDIUM_RISK): Prohibited Object detected independently
    - Rule 3 (MEDIUM_RISK): Sustained corroborated anomaly (CNN > 0.75 AND Gaze/Pose)
    - NORMAL              : Writing posture or uncorroborated physiological stretch
    """
    def __init__(self, window_seconds=5.0, effective_fps=8):
        self.maxlen = max(6, int(window_seconds * effective_fps))
        self.history = {}

    def evaluate(self, student_id, has_prohibited_obj, cnn_cheating_prob, gaze_aversion, pose_anomaly):
        if student_id not in self.history:
            self.history[student_id] = deque(maxlen=self.maxlen)

        biometric_cue = gaze_aversion or pose_anomaly
        corroborated_frame = (cnn_cheating_prob > 0.75) and biometric_cue
        self.history[student_id].append(1 if corroborated_frame else 0)

        anomaly_ratio = sum(self.history[student_id]) / max(1, len(self.history[student_id]))
        sustained_corroborated = (len(self.history[student_id]) >= 5) and (anomaly_ratio >= 0.50)

        if has_prohibited_obj and (cnn_cheating_prob > 0.65 or biometric_cue):
            return "HIGH_RISK", "MENCONTEK (HIGH RISK)", "Rule 1: Prohibited Object + Suspicious Pose/Gaze/CNN", (0, 0, 255)
        elif has_prohibited_obj:
            return "MEDIUM_RISK", "MENCOBA CURANG (MED RISK)", "Rule 2: Prohibited Object Detected Only", (0, 165, 255)
        elif sustained_corroborated:
            return "MEDIUM_RISK", "MENCOBA CURANG (MED RISK)", "Rule 3: Sustained Corroborated CNN + Gaze/Pose (>5s)", (0, 165, 255)
        else:
            return "NORMAL", "TIDAK MENCONTEK (NORMAL)", "Normal Activity / Filtered Distraction", (0, 200, 0)

def bbox_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    return interArea / float(boxAArea + 1e-6)

# ==============================================================================
# 4. MAIN CLI ENTRY POINT
# ==============================================================================
def run_recorded_proctoring(args):
    ckpt_target, custom_obj_pt = ensure_trained_weights(args.github_repo, args.release_tag)

    yolov8n_pt = download_file_safe(
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
        os.path.join(PRETRAINED_CACHE_DIR, "yolov8n.pt"), required=True
    )
    yolov8n_pose_pt = download_file_safe(
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-pose.pt",
        os.path.join(PRETRAINED_CACHE_DIR, "yolov8n-pose.pt"), required=False
    )

    yolo_person_detector = YOLO(yolov8n_pt)
    use_custom_obj = custom_obj_pt is not None and os.path.exists(custom_obj_pt)
    if use_custom_obj:
        print(f"[OK] Loaded Stage 2B Prohibited Object Detector: {custom_obj_pt}")
        yolo_obj_detector = YOLO(custom_obj_pt)
    else:
        print("[WARN] Custom Stage 2B weights missing; falling back to COCO phone/book detection.")
        yolo_obj_detector = yolo_person_detector

    biometric_pose = CalibratedBiometricAndPoseCPU(yolov8n_pose_pt, yaw_threshold=args.yaw_thresh)
    fusion_engine  = CorroboratedFusionEngine(window_seconds=5.0, effective_fps=int(args.record_fps))
    behavior_model = load_trained_behavior_model(ckpt_target)

    cap, active_idx, frame_w, frame_h = auto_open_a4tech_camera(preferred_index=args.camera, max_index=4)
    recorder = ResearchSessionRecorder(
        RUNS_ROOT_DIR, frame_w, frame_h, record_fps=args.record_fps, session_tag=args.tag
    )

    cached_student_boxes = []
    prohibited_boxes = []
    last_localization_time = 0.0
    session_start = time.time()
    frame_counter = 0

    print("[REC] Live surveillance active! Press 's' for manual snapshot, 'q' or 'ESC' to stop & save.")

    try:
        while True:
            t_frame_start = time.time()
            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                break

            frame_counter += 1
            now = time.time()
            elapsed_sec = now - session_start
            h, w = raw_frame.shape[:2]
            ann_frame = raw_frame.copy()

            # Stage 1 & 2A: 5-Second Interval Running for Student Localization
            t_det0 = time.time()
            if (now - last_localization_time) >= 5.0 or len(cached_student_boxes) == 0:
                det_res = yolo_person_detector.predict(raw_frame, classes=[0], conf=args.conf, device="cpu", verbose=False)[0]
                cached_student_boxes = [list(map(int, b.xyxy[0].cpu().numpy())) for b in det_res.boxes]
                last_localization_time = now

            # Stage 2B: Prohibited Object Detection (every 3rd frame on CPU)
            if frame_counter % 3 == 0:
                if use_custom_obj:
                    obj_res = yolo_obj_detector.predict(raw_frame, conf=args.conf, device="cpu", verbose=False)[0]
                else:
                    obj_res = yolo_person_detector.predict(raw_frame, classes=[67, 73], conf=args.conf, device="cpu", verbose=False)[0]
                prohibited_boxes = [list(map(int, b.xyxy[0].cpu().numpy())) for b in obj_res.boxes]
            det_ms = (time.time() - t_det0) * 1000.0

            student_rows_buffer = []
            pose_gaze_total_ms = 0.0
            cnn_total_ms = 0.0

            for idx, (x1, y1, x2, y2) in enumerate(cached_student_boxes):
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if (x2 - x1) < 30 or (y2 - y1) < 30:
                    continue

                roi_crop = cv2.resize(raw_frame[y1:y2, x1:x2], (224, 224))
                has_obj = any(bbox_iou([x1, y1, x2, y2], obox) > 0.05 for obox in prohibited_boxes)

                t_pg0 = time.time()
                raw_yaw, rel_yaw, pitch, gaze_flag, pose_flag = biometric_pose.analyze_roi(idx, roi_crop)
                pose_gaze_total_ms += (time.time() - t_pg0) * 1000.0

                t_cnn0 = time.time()
                with torch.no_grad():
                    roi_rgb = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2RGB)
                    tensor_in = table4_transform(roi_rgb).unsqueeze(0).to(DEVICE)
                    logits, _ = behavior_model(tensor_in)
                    cheat_prob = F.softmax(logits, dim=1)[0, 1].item()
                cnn_total_ms += (time.time() - t_cnn0) * 1000.0

                risk_level, status_text, trigger_logic, bgr_color = fusion_engine.evaluate(
                    student_id=idx,
                    has_prohibited_obj=has_obj,
                    cnn_cheating_prob=cheat_prob,
                    gaze_aversion=gaze_flag,
                    pose_anomaly=pose_flag
                )

                cv2.rectangle(ann_frame, (x1, y1), (x2, y2), bgr_color, 2)
                label = f"ID:{idx} {status_text} | dYaw:{int(rel_yaw)}d | P:{cheat_prob:.2f}"
                cv2.putText(ann_frame, label, (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr_color, 2)

                student_rows_buffer.append((
                    idx, (x1, y1, x2, y2), has_obj, raw_yaw, rel_yaw, pitch, gaze_flag, pose_flag,
                    cheat_prob, risk_level, status_text, trigger_logic, roi_crop
                ))

            for (ox1, oy1, ox2, oy2) in prohibited_boxes:
                cv2.rectangle(ann_frame, (ox1, oy1), (ox2, oy2), (255, 255, 0), 2)
                cv2.putText(ann_frame, "PROHIBITED ITEM", (ox1, max(20, oy1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            total_frame_ms = (time.time() - t_frame_start) * 1000.0
            fps = 1000.0 / max(1e-3, total_frame_ms)
            ts_iso = datetime.now().isoformat(timespec="milliseconds")

            banner = f"REC {elapsed_sec:06.1f}s | A4Tech 1080P (Cam {active_idx}) | {fps:.1f} FPS | Students: {len(student_rows_buffer)}"
            cv2.putText(ann_frame, banner, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

            recorder.write_videos(raw_frame, ann_frame)

            for item in student_rows_buffer:
                (idx, bbox, has_obj, raw_yaw, rel_yaw, pitch, gaze_flag, pose_flag,
                 cheat_prob, risk_level, status_text, trigger_logic, roi_crop) = item

                recorder.log_telemetry([
                    ts_iso, f"{elapsed_sec:.2f}", frame_counter, idx,
                    bbox[0], bbox[1], bbox[2], bbox[3],
                    int(has_obj), f"{raw_yaw:.2f}", f"{rel_yaw:.2f}", f"{pitch:.2f}",
                    int(gaze_flag), int(pose_flag), f"{cheat_prob:.4f}",
                    int(has_obj), int(gaze_flag or pose_flag), int(cheat_prob > 0.75),
                    risk_level, status_text,
                    f"{det_ms:.2f}", f"{pose_gaze_total_ms:.2f}",
                    f"{cnn_total_ms:.2f}", f"{total_frame_ms:.2f}", f"{fps:.2f}"
                ])

                recorder.maybe_log_alert(
                    elapsed_sec, frame_counter, idx, bbox, risk_level,
                    trigger_logic, rel_yaw, cheat_prob, has_obj,
                    ann_frame, roi_crop, cooldown_sec=5.0
                )

            if not args.no_display:
                cv2.imshow("Exam Cheating Detection (GitHub Deployment - Press q to Stop)", ann_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    recorder.save_manual_snapshot(frame_counter, raw_frame, ann_frame)
                elif key == ord("q") or key == 27:
                    break
    finally:
        cap.release()
        recorder.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Exam Cheating Detection (A4Tech FHD 1080P)")
    parser.add_argument("--camera", type=int, default=0, help="USB camera index (0 or 1)")
    parser.add_argument("--tag", type=str, default="A4Tech_Exam_Room", help="Session folder label")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO detection confidence threshold")
    parser.add_argument("--yaw-thresh", type=float, default=30.0, help="Relative yaw angle threshold (degrees)")
    parser.add_argument("--record-fps", type=float, default=8.0, help="Output MP4 frame rate")
    parser.add_argument("--github-repo", type=str, default=DEFAULT_GITHUB_REPO, help="owner/repo for weight auto-download")
    parser.add_argument("--release-tag", type=str, default=DEFAULT_RELEASE_TAG, help="GitHub Release tag (e.g., v1.0.0)")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV GUI window")
    args = parser.parse_args()

    try:
        run_recorded_proctoring(args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)