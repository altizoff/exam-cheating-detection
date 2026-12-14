# ==============================================================================
# FILE: test_live_a4tech_record.py
# Live A4Tech FHD 1080P Surveillance + Research Data Recorder (CPU Runtime)
# Saves:
#   1. raw_video.mp4 & annotated_video.mp4 (Dual Recording)
#   2. telemetry_log.csv (Per-frame latency, FPS, Yaw, Prob, & Unimodal Flags)
#   3. alert_events.csv (5-second alert payloads + manual_ground_truth column)
#   4. snapshots/ (Full annotated frames + 224x224 student ROI crops)
# Controls: Press 's' for manual snapshot | Press 'q' or 'ESC' to stop & save.
# ==============================================================================

import os
import sys
import csv
import time
import math
import shutil
import traceback
import urllib.request
from datetime import datetime
from collections import deque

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
# 1. PATHS & RECORDING SETTINGS
# ==============================================================================
DEVICE = torch.device("cpu")
CPU_THREADS = max(1, (os.cpu_count() or 4) - 1)
torch.set_num_threads(CPU_THREADS)

BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
PRETRAINED_CACHE_DIR = os.path.join(BASE_DIR, "pretrained_cache")
CHECKPOINT_DIR       = os.path.join(BASE_DIR, "trained_models")
RUNS_ROOT_DIR        = os.path.join(BASE_DIR, "surveillance_runs")

# Adjust RECORD_FPS to roughly match the FPS you observe on your CPU (e.g., 5.0 - 15.0)
RECORD_FPS           = 8.0
ALERT_COOLDOWN_SEC   = 5.0   # Minimum seconds between saved alert snapshots per student
INTERVAL_SECONDS     = 5.0   # Stage 1 Interval Running (student coordinate update interval)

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
        return dest_path
    try:
        print(f"  [Direct Download] Fetching {os.path.basename(dest_path)}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp, open(dest_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        return dest_path
    except Exception as e:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        if required:
            raise RuntimeError(f"Failed to download {os.path.basename(dest_path)}: {e}")
        return None

# ==============================================================================
# 2. RESEARCH SESSION RECORDER
# ==============================================================================
class ResearchSessionRecorder:
    def __init__(self, runs_root, frame_w, frame_h, record_fps=8.0, session_tag="A4Tech_Exam"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(runs_root, f"{session_tag}_{ts}")
        self.snap_dir    = os.path.join(self.session_dir, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)

        # Dual Video Writers (exact camera frame dimensions prevent empty MP4 files)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw_video_path = os.path.join(self.session_dir, "raw_video.mp4")
        self.ann_video_path = os.path.join(self.session_dir, "annotated_video.mp4")
        self.raw_writer = cv2.VideoWriter(self.raw_video_path, fourcc, record_fps, (frame_w, frame_h))
        self.ann_writer = cv2.VideoWriter(self.ann_video_path, fourcc, record_fps, (frame_w, frame_h))

        # Per-Frame Telemetry CSV (supports latency, FPS, and ablation analysis)
        self.telemetry_path = os.path.join(self.session_dir, "telemetry_log.csv")
        self.tel_file = open(self.telemetry_path, "w", newline="", encoding="utf-8")
        self.tel_writer = csv.writer(self.tel_file)
        self.tel_writer.writerow([
            "timestamp_iso", "elapsed_sec", "frame_id", "student_id",
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
            "has_prohibited_obj", "yaw_deg", "pitch_deg",
            "gaze_flag", "pose_flag", "cnn_cheat_prob",
            "yolo_only_alert", "pose_gaze_only_alert", "cnn_only_alert",
            "fused_risk_level", "status_label",
            "det_ms", "pose_gaze_ms", "cnn_ms", "total_frame_ms", "fps"
        ])

        # High/Medium Risk Alert Event Log (with manual_ground_truth column for paper metrics)
        self.alerts_path = os.path.join(self.session_dir, "alert_events.csv")
        self.alert_file = open(self.alerts_path, "w", newline="", encoding="utf-8")
        self.alert_writer = csv.writer(self.alert_file)
        self.alert_writer.writerow([
            "alert_id", "timestamp_iso", "elapsed_sec", "frame_id", "student_id",
            "bbox_coords", "risk_level", "triggering_logic",
            "yaw_deg", "cnn_cheat_prob", "has_prohibited_obj",
            "frame_snapshot_file", "roi_snapshot_file",
            "manual_ground_truth"  # Fill with TP (True Positive) or FP (False Positive) after review
        ])

        self.alert_counter = 0
        self.last_alert_time = {}
        print(f"[Recorder] Saving session artifacts to: {self.session_dir}")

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
        last_t = self.last_alert_time.get(student_id, -999.0)
        if (elapsed_sec - last_t) < cooldown_sec:
            return

        self.last_alert_time[student_id] = elapsed_sec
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
        print("\n[Recorder] All videos, CSV logs, and snapshots saved cleanly to:")
        print(f"           {self.session_dir}")

# ==============================================================================
# 3. CAMERA, MODELS & STAGE 3-5 MODULES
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
        print(f"[WARN] Checkpoint not found at {ckpt_path}. Using uncalibrated RexNet-150.")
        model = CSSCL_Overlap_Classifier(backbone_name="rexnet_150").to(DEVICE)
        model.eval()
        return model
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
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print(f"[OK] Loaded trained CS-SCL model ({backbone_name}) from: {ckpt_path}")
    return model

class BiometricAndPoseAnalyzerCPU:
    def __init__(self, pose_weights_path=None):
        self.face_mesh = None
        if HAS_MEDIAPIPE_FACEMESH:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.4, min_tracking_confidence=0.4
            )
        self.pose_model = YOLO(pose_weights_path) if pose_weights_path else None

    def analyze_roi(self, roi_bgr):
        yaw_deg, pitch_deg, gaze_aversion, pose_anomaly = 0.0, 0.0, False, False
        if self.face_mesh is not None:
            rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            res = self.face_mesh.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                nose = np.array([lm[1].x, lm[1].y])
                left_eye = np.array([lm[33].x, lm[33].y])
                right_eye = np.array([lm[263].x, lm[263].y])
                eye_center = (left_eye + right_eye) / 2.0
                d_eye = np.linalg.norm(right_eye - left_eye) + 1e-6
                yaw_deg = math.degrees(math.atan2(nose[0] - eye_center[0], d_eye)) * 2.2
                pitch_deg = math.degrees(math.atan2(nose[1] - eye_center[1], d_eye)) * 2.0
                gaze_aversion = abs(yaw_deg) > 28.0

        if self.pose_model is not None:
            pose_res = self.pose_model.predict(roi_bgr, conf=0.3, device="cpu", verbose=False)
            if len(pose_res) > 0 and pose_res[0].keypoints is not None and len(pose_res[0].keypoints.xy) > 0:
                kpts = pose_res[0].keypoints.xy[0].cpu().numpy()
                if kpts.shape[0] >= 11:
                    l_sh, r_sh = kpts[5], kpts[6]
                    l_wr, r_wr = kpts[9], kpts[10]
                    shoulder_slope = abs(l_sh[1] - r_sh[1]) / (abs(l_sh[0] - r_sh[0]) + 1e-5)
                    wrist_below_lap = (l_wr[1] > 205) or (r_wr[1] > 205)
                    pose_anomaly = (shoulder_slope > 0.45) or wrist_below_lap
                    if self.face_mesh is None and kpts[0][0] > 0 and kpts[1][0] > 0 and kpts[2][0] > 0:
                        eye_center = (kpts[1] + kpts[2]) / 2.0
                        d_eye = np.linalg.norm(kpts[2] - kpts[1]) + 1e-6
                        yaw_deg = math.degrees(math.atan2(kpts[0][0] - eye_center[0], d_eye)) * 2.2
                        gaze_aversion = abs(yaw_deg) > 28.0

        return yaw_deg, pitch_deg, gaze_aversion, pose_anomaly

class MultiModalFusionEngine:
    def __init__(self, window_seconds=5.0, effective_fps=6):
        self.maxlen = max(5, int(window_seconds * effective_fps))
        self.history = {}

    def evaluate(self, student_id, has_prohibited_obj, cnn_cheating_prob, gaze_aversion, pose_anomaly):
        if student_id not in self.history:
            self.history[student_id] = deque(maxlen=self.maxlen)

        frame_suspicious = (cnn_cheating_prob > 0.65) or gaze_aversion or pose_anomaly
        self.history[student_id].append(1 if frame_suspicious else 0)

        anomaly_ratio = sum(self.history[student_id]) / max(1, len(self.history[student_id]))
        sustained_anomaly = (len(self.history[student_id]) >= 4) and (anomaly_ratio >= 0.45)

        if has_prohibited_obj and (frame_suspicious or sustained_anomaly):
            return "HIGH_RISK", "MENCONTEK (HIGH RISK)", "Rule 1: Prohibited Object + Suspicious Pose/Gaze/CNN", (0, 0, 255)
        elif has_prohibited_obj:
            return "MEDIUM_RISK", "MENCOBA CURANG (MED RISK)", "Rule 2: Prohibited Object Detected Only", (0, 165, 255)
        elif sustained_anomaly:
            return "MEDIUM_RISK", "MENCOBA CURANG (MED RISK)", "Rule 3: Sustained Gaze/Pose/CNN Anomaly (>5s Window)", (0, 165, 255)
        else:
            return "NORMAL", "TIDAK MENCONTEK (NORMAL)", "Normal Activity / Filtered Distraction", (0, 200, 0)

def bbox_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    return interArea / float(boxAArea + 1e-6)

# ==============================================================================
# 4. MAIN LIVE RECORDING LOOP
# ==============================================================================
def run_recorded_proctoring(camera_index=0, session_tag="A4Tech_Exam"):
    yolov8n_pt = download_file_safe(
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
        os.path.join(PRETRAINED_CACHE_DIR, "yolov8n.pt"), required=True
    )
    yolov8n_pose_pt = download_file_safe(
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-pose.pt",
        os.path.join(PRETRAINED_CACHE_DIR, "yolov8n-pose.pt"), required=False
    )

    yolo_person_detector = YOLO(yolov8n_pt)
    obj_candidates = [
        os.path.join(CHECKPOINT_DIR, "yolov8_prohibited_best.pt"),
        os.path.join(BASE_DIR, "ECD_Stage2B", "yolov8_prohibited", "weights", "best.pt")
    ]
    custom_obj_pt = next((p for p in obj_candidates if os.path.exists(p)), None)
    use_custom_obj = custom_obj_pt is not None
    yolo_obj_detector = YOLO(custom_obj_pt) if use_custom_obj else yolo_person_detector

    biometric_pose = BiometricAndPoseAnalyzerCPU(yolov8n_pose_pt)
    fusion_engine  = MultiModalFusionEngine(window_seconds=5.0, effective_fps=int(RECORD_FPS))
    behavior_model = load_trained_behavior_model(os.path.join(CHECKPOINT_DIR, "rexnet150_csscl_best.pth"))

    cap, active_idx, frame_w, frame_h = auto_open_a4tech_camera(preferred_index=camera_index, max_index=4)
    recorder = ResearchSessionRecorder(RUNS_ROOT_DIR, frame_w, frame_h, record_fps=RECORD_FPS, session_tag=session_tag)

    cached_student_boxes = []
    prohibited_boxes = []
    last_localization_time = 0.0
    session_start = time.time()
    frame_counter = 0

    print("[REC] Recording active! Press 's' for snapshot, 'q' or 'ESC' to stop and finalize files.")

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

            # Stage 1 & 2: Detection Timing
            t_det0 = time.time()
            if (now - last_localization_time) >= INTERVAL_SECONDS or len(cached_student_boxes) == 0:
                det_res = yolo_person_detector.predict(raw_frame, classes=[0], conf=0.25, device="cpu", verbose=False)[0]
                cached_student_boxes = [list(map(int, b.xyxy[0].cpu().numpy())) for b in det_res.boxes]
                last_localization_time = now

            if frame_counter % 3 == 0:
                if use_custom_obj:
                    obj_res = yolo_obj_detector.predict(raw_frame, conf=0.25, device="cpu", verbose=False)[0]
                else:
                    obj_res = yolo_person_detector.predict(raw_frame, classes=[67, 73], conf=0.25, device="cpu", verbose=False)[0]
                prohibited_boxes = [list(map(int, b.xyxy[0].cpu().numpy())) for b in obj_res.boxes]
            det_ms = (time.time() - t_det0) * 1000.0

            # Process Each Student ROI
            student_rows_buffer = []
            pose_gaze_total_ms = 0.0
            cnn_total_ms = 0.0

            for idx, (x1, y1, x2, y2) in enumerate(cached_student_boxes):
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if (x2 - x1) < 30 or (y2 - y1) < 30:
                    continue

                roi_crop = cv2.resize(raw_frame[y1:y2, x1:x2], (224, 224))
                has_obj = any(bbox_iou([x1, y1, x2, y2], obox) > 0.05 for obox in prohibited_boxes)

                # Stage 3 Timing
                t_pg0 = time.time()
                yaw, pitch, gaze_flag, pose_flag = biometric_pose.analyze_roi(roi_crop)
                pose_gaze_total_ms += (time.time() - t_pg0) * 1000.0

                # Stage 4 Timing
                t_cnn0 = time.time()
                with torch.no_grad():
                    roi_rgb = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2RGB)
                    tensor_in = table4_transform(roi_rgb).unsqueeze(0).to(DEVICE)
                    logits, _ = behavior_model(tensor_in)
                    cheat_prob = F.softmax(logits, dim=1)[0, 1].item()
                cnn_total_ms += (time.time() - t_cnn0) * 1000.0

                # Stage 5 Fusion
                risk_level, status_text, trigger_logic, bgr_color = fusion_engine.evaluate(
                    student_id=idx,
                    has_prohibited_obj=has_obj,
                    cnn_cheating_prob=cheat_prob,
                    gaze_aversion=gaze_flag,
                    pose_anomaly=pose_flag
                )

                cv2.rectangle(ann_frame, (x1, y1), (x2, y2), bgr_color, 2)
                label = f"ID:{idx} {status_text} | Yaw:{int(yaw)}d | P:{cheat_prob:.2f}"
                cv2.putText(ann_frame, label, (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr_color, 2)

                student_rows_buffer.append((
                    idx, (x1, y1, x2, y2), has_obj, yaw, pitch, gaze_flag, pose_flag,
                    cheat_prob, risk_level, status_text, trigger_logic, roi_crop
                ))

            for (ox1, oy1, ox2, oy2) in prohibited_boxes:
                cv2.rectangle(ann_frame, (ox1, oy1), (ox2, oy2), (255, 255, 0), 2)
                cv2.putText(ann_frame, "PROHIBITED ITEM", (ox1, max(20, oy1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            total_frame_ms = (time.time() - t_frame_start) * 1000.0
            fps = 1000.0 / max(1e-3, total_frame_ms)
            ts_iso = datetime.now().isoformat(timespec="milliseconds")

            # Draw Recording Telemetry Banner on Annotated Video
            banner = f"REC {elapsed_sec:06.1f}s | A4Tech 1080P | {fps:.1f} FPS ({total_frame_ms:.0f}ms) | Students: {len(student_rows_buffer)}"
            cv2.putText(ann_frame, banner, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

            # Write Dual Videos & Log Telemetry Rows
            recorder.write_videos(raw_frame, ann_frame)

            for item in student_rows_buffer:
                (idx, bbox, has_obj, yaw, pitch, gaze_flag, pose_flag,
                 cheat_prob, risk_level, status_text, trigger_logic, roi_crop) = item

                yolo_only_alert      = int(has_obj)
                pose_gaze_only_alert = int(gaze_flag or pose_flag)
                cnn_only_alert       = int(cheat_prob > 0.65)

                recorder.log_telemetry([
                    ts_iso, f"{elapsed_sec:.2f}", frame_counter, idx,
                    bbox[0], bbox[1], bbox[2], bbox[3],
                    int(has_obj), f"{yaw:.2f}", f"{pitch:.2f}",
                    int(gaze_flag), int(pose_flag), f"{cheat_prob:.4f}",
                    yolo_only_alert, pose_gaze_only_alert, cnn_only_alert,
                    risk_level, status_text,
                    f"{det_ms:.2f}", f"{pose_gaze_total_ms:.2f}",
                    f"{cnn_total_ms:.2f}", f"{total_frame_ms:.2f}", f"{fps:.2f}"
                ])

                recorder.maybe_log_alert(
                    elapsed_sec, frame_counter, idx, bbox, risk_level,
                    trigger_logic, yaw, cheat_prob, has_obj,
                    ann_frame, roi_crop, cooldown_sec=ALERT_COOLDOWN_SEC
                )

            cv2.imshow("Exam Cheating Detection (RECORDING - Press q to Stop)", ann_frame)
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
    try:
        # Change camera_index=1 if index 0 opens your built-in laptop webcam
        run_recorded_proctoring(camera_index=0, session_tag="A4Tech_Exam_Room")
    except Exception:
        traceback.print_exc()
        sys.exit(1)