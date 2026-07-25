import json
import os
import threading
from datetime import datetime

DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
DATA_FILE = os.path.join(DATA_DIR, "counts.json")

VEHICLE_KEYS = ["Motor", "Mobil", "Bus", "Minibus", "Truk"]

_lock = threading.Lock()


def _ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _load() -> dict:
    _ensure_dir()
    if not os.path.exists(DATA_FILE):
        return {}
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save(data: dict):
    _ensure_dir()
    tmp = DATA_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, DATA_FILE)


def _empty_cam() -> dict:
    return {
        "counts": {k: 0 for k in VEHICLE_KEYS},
        "hourly": {},
        "last_updated": "",
    }


# ── Persistent count per kamera ───────────────────────────────────────────────

def load_counts(cam_id: str) -> dict[str, int]:
    """
    Load count_total kamera dari hari ini.
    Return dict kosong kalau belum ada data.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        data = _load()
    cam = data.get(today, {}).get(cam_id, _empty_cam())
    counts = cam.get("counts", {})
    # Hanya return key yang ada isinya supaya defaultdict di detector tetap bersih
    return {k: v for k, v in counts.items() if v > 0}


def save_counts(cam_id: str, count_total: dict):
    """
    Simpan snapshot count_total kamera ke counts.json.
    Dipanggil dari stream_manager tiap 30 detik dan saat stop.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _lock:
        data = _load()

        if today not in data:
            data[today] = {}
        if cam_id not in data[today]:
            data[today][cam_id] = _empty_cam()

        cam = data[today][cam_id]

        # Update snapshot counts
        for k in VEHICLE_KEYS:
            cam["counts"][k] = count_total.get(k, 0)

        cam["last_updated"] = ts
        _save(data)


# ── Public API (history & analytics) ─────────────────────────────────────────

def save_count(cam_id: str, cls: str, count_total: dict):
    now       = datetime.now()
    today     = now.strftime("%Y-%m-%d")
    hour      = now.strftime("%H")
    ts        = now.strftime("%Y-%m-%d %H:%M:%S")

    with _lock:
        data = _load()

        if today not in data:
            data[today] = {}
        if cam_id not in data[today]:
            data[today][cam_id] = _empty_cam()

        cam = data[today][cam_id]

        for k, v in count_total.items():
            cam["counts"][k] = v

        if hour not in cam["hourly"]:
            cam["hourly"][hour] = {k: 0 for k in VEHICLE_KEYS}

        cam["hourly"][hour][cls] = cam["hourly"][hour].get(cls, 0) + 1
        cam["last_updated"] = ts

        _save(data)


def get_today(cam_id: str = None) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        data = _load()

    day_data = data.get(today, {})

    if cam_id:
        return day_data.get(cam_id, _empty_cam())

    return {
        "date":    today,
        "cameras": day_data,
        "total":   _aggregate(day_data),
    }


def get_history(days: int = 7, cam_id: str = None) -> list:
    with _lock:
        data = _load()

    dates  = sorted(data.keys(), reverse=True)[:days]
    result = []

    for date in dates:
        day = data[date]
        if cam_id:
            entry = {
                "date":   date,
                "counts": day.get(cam_id, _empty_cam())["counts"],
            }
        else:
            entry = {
                "date":   date,
                "counts": _aggregate(day),
            }
        result.append(entry)

    return result


def get_hourly_today(cam_id: str = None) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        data = _load()

    day_data = data.get(today, {})

    if cam_id:
        return day_data.get(cam_id, _empty_cam()).get("hourly", {})

    merged: dict[str, dict] = {}
    for cam in day_data.values():
        for hour, counts in cam.get("hourly", {}).items():
            if hour not in merged:
                merged[hour] = {k: 0 for k in VEHICLE_KEYS}
            for cls, val in counts.items():
                merged[hour][cls] = merged[hour].get(cls, 0) + val

    return merged


def reset_today(cam_id: str = None):
    today = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        data = _load()
        if today in data:
            if cam_id:
                data[today].pop(cam_id, None)
            else:
                data.pop(today, None)
        _save(data)


# ── Helper ────────────────────────────────────────────────────────────────────

def _aggregate(day_data: dict) -> dict:
    total = {k: 0 for k in VEHICLE_KEYS}
    for cam in day_data.values():
        for cls, val in cam.get("counts", {}).items():
            if cls in total:
                total[cls] += val
    return total