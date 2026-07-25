import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from collections import defaultdict, deque, Counter
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="supervision")

# ── Kelas kendaraan ───────────────────────────────────────────────────────
VEHICLE_CLASSES = {
    2: "Mobil",
    3: "Motor",
    5: "Bus",
    7: "Truk",
    8: "Minibus",
}

CLASS_COLORS = {
    "Motor":   (34,  197,  94),
    "Mobil":   (96,  165, 250),
    "Bus":     (245, 158,  11),
    "Minibus": (245, 158,  11),
    "Truk":    (248, 113, 113),
}

MINIBUS_MIN_AREA = 6000
MINIBUS_MAX_AREA = 15000

DEFAULT_CONFIG = {
    "confidence": 0.3,
    "iou":        0.5,
    "model_path": "yolov8n.pt",
    # Polygon zona deteksi — list of [x, y]
    # Kalau kosong, seluruh frame dihitung
    "polygon":    [],
}


class VehicleDetector:

    def __init__(self, cam_id: str, rtsp_url: str, config: dict = None):
        self.cam_id   = cam_id
        self.rtsp_url = rtsp_url
        self.cfg      = {**DEFAULT_CONFIG, **(config or {})}

        self.model   = YOLO(self.cfg["model_path"])
        self.tracker = sv.ByteTrack()

        self.count_total:    dict[str, int] = defaultdict(int)
        self.count_in:       dict[str, int] = defaultdict(int)
        self.count_out:      dict[str, int] = defaultdict(int)
        self.id_counted:     set[int] = set()   # ID yang sudah dihitung masuk zona

        self._class_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=7))
        self._class_lock:    dict[int, str]   = {}

        # Polygon zona
        self._polygon: np.ndarray | None = None
        self._init_polygon()

        self._fps_times: deque = deque(maxlen=30)
        self.fps:        float = 0.0

        self.connected    = False
        self.last_error   = ""
        self.total_frames = 0

    # ── Polygon ───────────────────────────────────────────────────────────

    def _init_polygon(self):
        pts = self.cfg.get("polygon", [])
        if pts and len(pts) >= 3:
            self._polygon = np.array(pts, dtype=np.int32)
            import logging
            logging.getLogger(__name__).info(
                f"[{self.cam_id}] Polygon zona: {len(pts)} titik"
            )
        else:
            self._polygon = None

    def _point_in_polygon(self, cx: int, cy: int) -> bool:
        """Cek apakah centroid kendaraan ada di dalam polygon zona."""
        if self._polygon is None:
            return True   # tidak ada polygon → seluruh frame
        return cv2.pointPolygonTest(self._polygon, (float(cx), float(cy)), False) >= 0

    # ── Helpers ───────────────────────────────────────────────────────────

    def _resolve_class(self, track_id: int, raw_class_id: int, box: np.ndarray) -> str | None:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)

        if raw_class_id == 2:
            label = "Minibus" if MINIBUS_MIN_AREA <= area <= MINIBUS_MAX_AREA else "Mobil"
        else:
            label = VEHICLE_CLASSES.get(raw_class_id)

        if label is None:
            return None

        hist = self._class_history[track_id]
        hist.append(label)

        if track_id in self._class_lock:
            return self._class_lock[track_id]

        if len(hist) >= 5:
            majority = Counter(hist).most_common(1)[0][0]
            self._class_lock[track_id] = majority
            return majority

        return label

    def _update_fps(self):
        now = time.time()
        self._fps_times.append(now)
        if len(self._fps_times) >= 2:
            elapsed = self._fps_times[-1] - self._fps_times[0]
            if elapsed > 0:
                self.fps = round((len(self._fps_times) - 1) / elapsed, 1)

    # ── Main process ──────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        self._update_fps()
        self.total_frames += 1

        results = self.model.predict(
            frame,
            conf=self.cfg["confidence"],
            iou=self.cfg.get("iou", 0.5),
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False,
        )[0]

        detections   = sv.Detections.from_ultralytics(results)
        vehicle_mask = np.isin(detections.class_id, list(VEHICLE_CLASSES.keys()))
        detections   = detections[vehicle_mask]
        detections   = self.tracker.update_with_detections(detections)

        labels = []
        for i, tid in enumerate(
            detections.tracker_id if detections.tracker_id is not None else []
        ):
            cls = self._resolve_class(
                int(tid), int(detections.class_id[i]), detections.xyxy[i]
            )
            labels.append(cls or "?")

        # ── Counting: centroid masuk polygon ──────────────────────────────
        for i, box in enumerate(detections.xyxy):
            tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            cls = labels[i]
            if cls == "?" or tid < 0:
                continue

            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            in_zone = self._point_in_polygon(cx, cy)

            if in_zone and tid not in self.id_counted:
                self.id_counted.add(tid)
                self.count_in[cls]    += 1
                self.count_total[cls] += 1

        annotated = self._annotate(frame.copy(), detections, labels)

        return annotated, {
            "cam_id":        self.cam_id,
            "fps":           self.fps,
            "count_total":   dict(self.count_total),
            "count_in":      dict(self.count_in),
            "count_out":     dict(self.count_out),
            "active_tracks": len(detections),
        }

    # ── Annotate ──────────────────────────────────────────────────────────

    def _annotate(self, frame: np.ndarray, detections: sv.Detections, labels: list[str]) -> np.ndarray:
        # Gambar polygon zona
        if self._polygon is not None:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self._polygon], (37, 99, 235))
            cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
            cv2.polylines(frame, [self._polygon], isClosed=True, color=(59, 130, 246), thickness=2)
            # Label zona
            cx = int(self._polygon[:, 0].mean())
            cy = int(self._polygon[:, 1].mean())
            cv2.putText(frame, "ZONA", (cx - 20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (59, 130, 246), 1, cv2.LINE_AA)

        # Bounding box per deteksi
        for i, box in enumerate(detections.xyxy):
            x1, y1, x2, y2 = map(int, box)
            cls   = labels[i] if i < len(labels) else "?"
            tid   = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            conf  = float(detections.confidence[i]) if detections.confidence is not None else 0.0
            color = CLASS_COLORS.get(cls, (200, 200, 200))

            # Warna lebih terang kalau sudah dihitung
            counted = tid in self.id_counted
            thickness = 2 if not counted else 3

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            label_text = f"{cls} #{tid} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label_text, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

            # Centroid dot
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 3, color, -1)

        # Counter overlay kiri atas
        y_off = 24
        for text, color in [
            (f"Motor:  {self.count_total.get('Motor', 0)}",  CLASS_COLORS["Motor"]),
            (f"Mobil:  {self.count_total.get('Mobil', 0)}",  CLASS_COLORS["Mobil"]),
            (f"Bus:    {self.count_total.get('Bus', 0) + self.count_total.get('Minibus', 0)}", CLASS_COLORS["Bus"]),
            (f"Truk:   {self.count_total.get('Truk', 0)}",   CLASS_COLORS["Truk"]),
            (f"FPS:    {self.fps}",                           (148, 163, 184)),
        ]:
            cv2.putText(frame, text, (10, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            y_off += 20

        return frame

    def update_config(self, new_config: dict):
        """Update config tanpa restart (dipanggil saat hot-reload)."""
        self.cfg.update(new_config)
        self._init_polygon()

    def reset_counts(self):
        self.count_total.clear()
        self.count_in.clear()
        self.count_out.clear()
        self.id_counted.clear()
        self._class_history.clear()
        self._class_lock.clear()