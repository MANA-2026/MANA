import io
import os
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from ultralytics import YOLO

# --- PyTorch/Torchvision for NMS ---
import torch
from torchvision.ops import nms

from time import time

from droidbot.paths import YOLO_MODEL_PATH
MODEL_PATH = YOLO_MODEL_PATH

# 后处理参数
INITIAL_CONF_THRESHOLD = 0.1
IOU_THRESHOLD = 0.1

app = FastAPI(title="YOLOv8 Post-Processed Detection API")

try:
    model = YOLO(MODEL_PATH)
    print(f"YOLO model loaded successfully from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"Error loading YOLO model: {e}")

def parse_detection_results(results):
    """从 ultralytics 的 results 对象中解析检测结果。"""
    detections = []
    if not results or not results[0]:
        return detections
    result = results[0]
    boxes = result.boxes.xyxy.tolist()
    scores = result.boxes.conf.tolist()
    class_ids = result.boxes.cls.tolist()
    class_names = result.names
    for box, score, class_id in zip(boxes, scores, class_ids):
        detections.append({
            'box': box,
            'score': score,
            'class_id': int(class_id),
            'class_name': class_names[int(class_id)]
        })
    return detections

def apply_nms_per_class(detections, iou_threshold=0.5):
    """按类别应用NMS。"""
    detections_by_class = {}
    for det in detections:
        class_id = det['class_id']
        if class_id not in detections_by_class:
            detections_by_class[class_id] = []
        detections_by_class[class_id].append(det)
    final_detections = []
    for class_id, dets in detections_by_class.items():
        if not dets:
            continue
        boxes = torch.tensor([d['box'] for d in dets], dtype=torch.float32)
        scores = torch.tensor([d['score'] for d in dets], dtype=torch.float32)
        indices_to_keep = nms(boxes, scores, iou_threshold)
        for idx in indices_to_keep:
            final_detections.append(dets[idx])
    return final_detections

@app.get("/")
def read_root():
    return {"message": "Welcome to the YOLOv8 Post-Processed Detection API. Use the /detect/ endpoint to get results."}

@app.post("/detect/")
async def detect_and_postprocess(file: UploadFile = File(...)):
    """
    接收图片，进行YOLO目标检测，并应用后处理（NMS），最终返回干净的检测结果。
    """
    start_time = time()
    if not model:
        raise HTTPException(status_code=503, detail="Model is not loaded or failed to load.")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    # 读取图片内容
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    results = model.predict(source=image, conf=INITIAL_CONF_THRESHOLD, verbose=False)

    raw_detections = parse_detection_results(results)

    final_detections = apply_nms_per_class(raw_detections, iou_threshold=IOU_THRESHOLD)
    
    final_detections.sort(key=lambda x: x['score'], reverse=True)

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Detection and post-processing took {elapsed_time:.3f} seconds.")

    # 4. 返回后处理后的结果
    return {
        "message": "Detection successful",
        "raw_detection_count": len(raw_detections),
        "final_detection_count": len(final_detections),
        "detections": final_detections
    }

if __name__ == "__main__":
    uvicorn.run("yolo_server:app", host="0.0.0.0", port=8000, reload=True)

    # uvicorn yolo_server:app --host 0.0.0.0 --port 8000