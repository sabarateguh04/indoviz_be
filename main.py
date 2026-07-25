"""
Traffic VMS — Python Backend
FastAPI server dengan hot-reload kamera dari cameras.json
"""

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from stream_manager import StreamManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ── Path ke cameras.json (dari frontend/data/) ────────────────────────────
BASE_DIR     = Path(__file__).parent
CAMERAS_JSON = BASE_DIR.parent / "frontend" / "data" / "cameras.json"

def load_cameras_from_json() -> list[dict]:
    """Baca cameras.json, return hanya yang active=true."""
    if not CAMERAS_JSON.exists():
        logger.warning(f"cameras.json tidak ditemukan di {CAMERAS_JSON}")
        return []
    try:
        with open(CAMERAS_JSON, "r") as f:
            cams = json.load(f)
        active = [c for c in cams if c.get("active", True)]
        logger.info(f"Loaded {len(active)} active cameras dari cameras.json")
        return active
    except Exception as e:
        logger.error(f"Gagal baca cameras.json: {e}")
        return []

manager = StreamManager()

# ── Offline frame placeholder ─────────────────────────────────────────────
_OFFLINE_FRAME: bytes | None = None

def get_offline_frame() -> bytes:
    global _OFFLINE_FRAME
    if _OFFLINE_FRAME:
        return _OFFLINE_FRAME
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "NO SIGNAL",       (200, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 70, 90), 2)
    cv2.putText(img, "Reconnecting...", (215, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 60, 80), 1)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    _OFFLINE_FRAME = buf.tobytes()
    return _OFFLINE_FRAME


# ── WebSocket connection manager ──────────────────────────────────────────
class WSConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
        logger.info(f"WS client terhubung. Total: {len(self.active)}")

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)
        logger.info(f"WS client putus. Sisa: {len(self.active)}")

    async def broadcast(self, data: Any):
        if not self.active:
            return
        msg = json.dumps(data)
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = WSConnectionManager()


# ── Broadcast stats loop ──────────────────────────────────────────────────
async def broadcast_stats_loop():
    while True:
        try:
            stats = manager.all_stats()
            if stats:
                payload = dict(stats)
                payload["_ts"] = time.time()
                await ws_manager.broadcast({"type": "stats", "data": payload})
        except Exception as e:
            logger.error(f"Broadcast error: {e}", exc_info=True)
        await asyncio.sleep(0.5)


# ── Start kamera dari JSON ─────────────────────────────────────────────────
def start_cameras_from_json():
    cams = load_cameras_from_json()
    if not cams:
        logger.warning("Tidak ada kamera aktif di cameras.json")
        return
    for cam in cams:
        cam_id   = cam["cam_id"]
        rtsp_url = cam["rtsp_url"]
        config   = cam.get("config", {})
        if not manager.get_camera(cam_id):
            manager.add_camera(cam_id, rtsp_url, config)
    logger.info(f"Kamera aktif: {list(manager._cameras.keys())}")


# ── Lifespan ──────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Memulai IndoVIS backend...")
    start_cameras_from_json()

    broadcast_task = asyncio.create_task(broadcast_stats_loop())
    logger.info("Broadcast loop dimulai.")

    yield

    broadcast_task.cancel()
    try:
        await broadcast_task
    except asyncio.CancelledError:
        pass
    logger.info("Menghentikan semua stream...")
    manager.stop_all()


# ── App ───────────────────────────────────────────────────────────────────
app = FastAPI(title="IndoVIS Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    cams = manager.all_stats()
    return {"status": "ok", "cameras": len(cams), "cam_ids": list(cams.keys())}


@app.get("/cameras")
def list_cameras():
    return manager.all_stats()


@app.get("/stream/{cam_id}")
def video_stream(cam_id: str):
    cam = manager.get_camera(cam_id)

    def generate():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            frame = cam.get_frame() if cam else None
            yield boundary + (frame or get_offline_frame()) + b"\r\n"
            time.sleep(1 / 25)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        while True:
            data = await ws.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("action") == "reset" and "cam_id" in msg:
                    cam = manager.get_camera(msg["cam_id"])
                    if cam:
                        cam.reset_counts()
                        await ws.send_text(json.dumps({
                            "type": "ack", "action": "reset", "cam_id": msg["cam_id"]
                        }))
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)


# ── Admin: hot-reload cameras ─────────────────────────────────────────────
@app.post("/admin/reload-cameras")
def reload_cameras():
    """
    Dipanggil dari FE Node.js setelah admin ubah cameras.json.
    Stop semua kamera lama, start ulang dari cameras.json terbaru.
    """
    logger.info("Hot-reload cameras diminta...")

    # Stop semua kamera yang sedang jalan
    old_ids = list(manager._cameras.keys())
    for cid in old_ids:
        manager.remove_camera(cid)
        logger.info(f"  Stopped: {cid}")

    # Start ulang dari JSON terbaru
    start_cameras_from_json()

    new_ids = list(manager._cameras.keys())
    logger.info(f"Hot-reload selesai. Kamera aktif: {new_ids}")
    return {"status": "reloaded", "cameras": new_ids}


# ── Camera management REST ────────────────────────────────────────────────

class AddCameraRequest(BaseModel):
    cam_id:   str
    rtsp_url: str
    config:   dict = {}


@app.post("/cameras", status_code=201)
def add_camera(req: AddCameraRequest):
    if manager.get_camera(req.cam_id):
        raise HTTPException(400, f"Kamera {req.cam_id} sudah ada")
    manager.add_camera(req.cam_id, req.rtsp_url, req.config)
    return {"status": "added", "cam_id": req.cam_id}


@app.delete("/cameras/{cam_id}")
def remove_camera(cam_id: str):
    if not manager.get_camera(cam_id):
        raise HTTPException(404, f"Kamera {cam_id} tidak ditemukan")
    manager.remove_camera(cam_id)
    return {"status": "removed", "cam_id": cam_id}


@app.post("/cameras/{cam_id}/reset")
def reset_camera(cam_id: str):
    cam = manager.get_camera(cam_id)
    if not cam:
        raise HTTPException(404, f"Kamera {cam_id} tidak ditemukan")
    cam.reset_counts()
    return {"status": "reset", "cam_id": cam_id}


@app.get("/cameras/{cam_id}/history")
def camera_history(cam_id: str):
    cam = manager.get_camera(cam_id)
    if not cam:
        raise HTTPException(404, f"Kamera {cam_id} tidak ditemukan")
    return cam.get_stats_history()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)