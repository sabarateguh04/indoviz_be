import cv2
import threading
import time
import logging
from collections import deque
from detector import VehicleDetector
import storage

logger = logging.getLogger(__name__)

AUTO_SAVE_INTERVAL = 30   # detik


class CameraStream:
    """
    Satu thread per kamera.
    Baca RTSP → proses frame → simpan latest frame + stats.
    Count persisten: load dari storage saat init, auto-save tiap 30 detik dan saat stop.
    """

    RECONNECT_DELAY = 5

    def __init__(self, cam_id: str, rtsp_url: str, config: dict = None):
        self.cam_id   = cam_id
        self.rtsp_url = rtsp_url

        self.detector = VehicleDetector(cam_id, rtsp_url, config)

        # ── Load count tersimpan dari hari ini ────────────────────────────
        saved = storage.load_counts(cam_id)
        if saved:
            self.detector.count_total.update(saved)
            logger.info(f"[{cam_id}] Lanjut dari count tersimpan: {dict(saved)}")
        else:
            logger.info(f"[{cam_id}] Tidak ada count tersimpan, mulai dari 0")

        # Shared state
        self._lock          = threading.Lock()
        self._latest_frame  = None
        self._latest_stats  = {
            "cam_id": cam_id, "fps": 0, "connected": False,
            "count_total": {}, "count_in": {}, "count_out": {},
            "active_tracks": 0,
        }
        self._jpeg_quality  = 80

        self._stats_history: deque = deque(maxlen=3600)

        self._running       = False
        self._thread: threading.Thread | None = None
        self._save_thread: threading.Thread | None = None

    # ── Public API ─────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name=f"cam-{self.cam_id}"
        )
        self._thread.start()

        # Auto-save thread terpisah supaya tidak ganggu loop utama
        self._save_thread = threading.Thread(
            target=self._autosave_loop, daemon=True, name=f"save-{self.cam_id}"
        )
        self._save_thread.start()

        logger.info(f"[{self.cam_id}] Stream thread started → {self.rtsp_url}")

    def stop(self):
        self._running = False

        # Final save sebelum benar-benar stop
        self._persist_counts()
        logger.info(f"[{self.cam_id}] Count tersimpan saat stop")

        if self._thread:
            self._thread.join(timeout=5)
        logger.info(f"[{self.cam_id}] Stream stopped")

    def get_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_frame

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._latest_stats)

    def get_stats_history(self) -> list:
        with self._lock:
            return list(self._stats_history)

    def reset_counts(self):
        self.detector.reset_counts()
        storage.reset_today(self.cam_id)   # hapus juga dari storage
        with self._lock:
            self._stats_history.clear()
        logger.info(f"[{self.cam_id}] Count di-reset")

    # ── Persist helper ─────────────────────────────────────────────────────

    def _persist_counts(self):
        try:
            storage.save_counts(self.cam_id, dict(self.detector.count_total))
        except Exception as e:
            logger.error(f"[{self.cam_id}] Gagal simpan count: {e}")

    def _autosave_loop(self):
        """Simpan count ke storage tiap AUTO_SAVE_INTERVAL detik."""
        while self._running:
            time.sleep(AUTO_SAVE_INTERVAL)
            if not self._running:
                break
            self._persist_counts()
            logger.debug(f"[{self.cam_id}] Auto-save count: {dict(self.detector.count_total)}")

    # ── Internal loop ──────────────────────────────────────────────────────

    def _loop(self):
        while self._running:
            cap = self._open_capture()
            if cap is None:
                self._set_disconnected("Gagal buka stream")
                time.sleep(self.RECONNECT_DELAY)
                continue

            self.detector.connected = True
            logger.info(f"[{self.cam_id}] Terhubung ke {self.rtsp_url}")

            while self._running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    logger.warning(f"[{self.cam_id}] Frame kosong, reconnect...")
                    break

                try:
                    annotated, stats = self.detector.process_frame(frame)
                    stats["connected"] = True

                    ok, buf = cv2.imencode(
                        ".jpg", annotated,
                        [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
                    )
                    jpeg = buf.tobytes() if ok else None

                    with self._lock:
                        self._latest_frame = jpeg
                        self._latest_stats = stats
                        self._latest_stats["connected"] = True
                        if not self._stats_history or \
                                time.time() - self._stats_history[-1].get("ts", 0) >= 1.0:
                            self._stats_history.append({**stats, "ts": time.time()})

                except Exception as e:
                    logger.error(f"[{self.cam_id}] Error proses frame: {e}")

            cap.release()
            self._set_disconnected("Stream terputus")
            time.sleep(self.RECONNECT_DELAY)

    def _open_capture(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _set_disconnected(self, reason: str):
        self.detector.connected = False
        self.detector.last_error = reason
        with self._lock:
            self._latest_frame = None
            self._latest_stats["connected"] = False
            self._latest_stats["last_error"] = reason


class StreamManager:
    """Kelola semua kamera. Entry point dari main.py."""

    def __init__(self):
        self._cameras: dict[str, CameraStream] = {}

    def add_camera(self, cam_id: str, rtsp_url: str, config: dict = None) -> CameraStream:
        if cam_id in self._cameras:
            logger.warning(f"Kamera {cam_id} sudah ada, skip")
            return self._cameras[cam_id]

        cam = CameraStream(cam_id, rtsp_url, config)
        self._cameras[cam_id] = cam
        cam.start()
        return cam

    def remove_camera(self, cam_id: str):
        if cam_id in self._cameras:
            self._cameras[cam_id].stop()   # stop() sudah include final save
            del self._cameras[cam_id]

    def get_camera(self, cam_id: str) -> CameraStream | None:
        return self._cameras.get(cam_id)

    def all_stats(self) -> dict:
        return {cid: cam.get_stats() for cid, cam in self._cameras.items()}

    def stop_all(self):
        for cam in self._cameras.values():
            cam.stop()
        self._cameras.clear()