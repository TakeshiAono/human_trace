import os
import uuid
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from ultralytics import YOLO
import cv2


# ========= 設定 =========
UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI()

# CORS（ローカルの index.html から叩くのでゆるめに許可）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静的ファイル (アップロードした動画を配信する)
app.mount("/static", StaticFiles(directory="static"), name="static")

# YOLO モデルを事前ロード（初回はダウンロードされるので少し時間かかる）
yolo_model = YOLO("yolov8n.pt")


def run_detection(video_path: str) -> Dict[str, Any]:
    """
    動画に対して YOLO + ByteTrack で人物検出＆追跡を実行。
    各時刻ごとのバウンディングボックスと track_id を返す。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("動画を開けませんでした")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # 推論（stream=True でフレームごとに逐次取得）
    results_generator = yolo_model.track(
        source=video_path,
        stream=True,
        classes=[0],          # 0 = person (COCO)
        conf=0.4,
        tracker="bytetrack.yaml",
        persist=True,
    )

    frames: List[Dict[str, Any]] = []
    unique_ids = set()

    frame_idx = 0
    for res in results_generator:
        frame_idx += 1
        time_sec = frame_idx / fps

        boxes_data = []
        if res.boxes is not None and res.boxes.id is not None:
            ids = res.boxes.id.int().tolist()
            xyxy = res.boxes.xyxy.tolist()  # [x1, y1, x2, y2] の配列
            for tid, bbox in zip(ids, xyxy):
                x1, y1, x2, y2 = bbox
                tid = int(tid)
                unique_ids.add(tid)
                boxes_data.append({
                    "id": tid,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                })

        frames.append({
            "t": time_sec,
            "boxes": boxes_data,
        })

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frames,
        "unique_people_count": len(unique_ids),
    }


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    # 拡張子を維持して一意なファイル名にする
    ext = os.path.splitext(file.filename)[1]
    unique_name = f"{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)

    # 動画保存
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # 人物検出 & 追跡
    detection_result = run_detection(save_path)

    # ブラウザからアクセスできるURL
    video_url = f"/static/uploads/{unique_name}"

    return {
        "videoUrl": video_url,
        "detection": detection_result,
    }


# 動作確認用（直接アップロード済み動画を返したい場合など）
@app.get("/video/{filename}")
def get_video(filename: str):
    path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(path):
        return {"error": "not found"}
    return FileResponse(path)
