import os
import json
import time
import cv2
import requests
from ultralytics import YOLO
import paho.mqtt.client as mqtt

from bbox_utils import extract_target_bbox_info

MODEL_PATH = "/home/nolsheep/pjrobotic/deployment/jetson_main/model/best.pt"
WEB_API_URL = "https://firedetect-production.up.railway.app/api/main_detect"

CAMERA_INDEX = 2

BASE_OUTPUT_DIR = "/home/nolsheep/pjrobotic/deployment/jetson_main/output"
RAW_DIR = os.path.join(BASE_OUTPUT_DIR, "raw")
RESULT_DIR = os.path.join(BASE_OUTPUT_DIR, "result")

DETECT_CLASSES = {"fire", "smoke"}
CONF_THRESHOLD = 0.50
COOLDOWN_SECONDS = 5

MQTT_BROKER = "10.240.210.163"
MQTT_PORT = 1883
MQTT_TOPIC = "fire/alert"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 15
PROCESS_EVERY_N_FRAMES = 2
SHOW_FPS_LOG = True

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

mqtt_client = mqtt.Client()
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
mqtt_client.loop_start()


def extract_detection_details(result):
    detections = []

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    class_ids = boxes.cls.tolist()
    confidences = boxes.conf.tolist()

    for cls_id, conf in zip(class_ids, confidences):
        class_name = result.names[int(cls_id)]
        detections.append({
            "class_name": class_name,
            "confidence": round(float(conf) * 100, 2)
        })

    return detections


def get_detection_status(detections):
    if not detections:
        return "ไม่พบวัตถุที่โมเดลตรวจจับได้"

    class_names_lower = [d["class_name"].lower() for d in detections]
    has_fire = "fire" in class_names_lower
    has_smoke = "smoke" in class_names_lower

    if has_fire and has_smoke:
        return "พบไฟและควัน"
    elif has_fire:
        return "พบไฟ"
    elif has_smoke:
        return "พบควัน"
    else:
        return "พบวัตถุอื่นที่โมเดลรู้จัก"


def build_summary_message(detections):
    if not detections:
        return "ระบบไม่พบวัตถุที่ตรงกับคลาสในโมเดลจากภาพนี้"

    total_objects = len(detections)
    unique_classes = sorted(set(d["class_name"] for d in detections))
    max_conf = max(d["confidence"] for d in detections)
    class_text = ", ".join(unique_classes)

    return (
        f"ตรวจพบวัตถุทั้งหมด {total_objects} รายการ | "
        f"คลาสที่พบ: {class_text} | "
        f"confidence สูงสุด: {max_conf}%"
    )


def save_images(frame, plotted_frame):
    ts = time.strftime("%Y%m%d_%H%M%S")

    raw_path = os.path.join(RAW_DIR, f"raw_{ts}.jpg")
    result_path = os.path.join(RESULT_DIR, f"result_{ts}.jpg")

    raw_ok = cv2.imwrite(raw_path, frame)
    result_ok = cv2.imwrite(result_path, plotted_frame)

    if not raw_ok:
        raise RuntimeError(f"save raw image failed: {raw_path}")

    if not result_ok:
        raise RuntimeError(f"save result image failed: {result_path}")

    return raw_path, result_path


def send_to_web(raw_path, result_path, detections, status, summary_message):
    max_confidence = max([d["confidence"] for d in detections], default=0)

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"raw_path not found: {raw_path}")

    if not os.path.exists(result_path):
        raise FileNotFoundError(f"result_path not found: {result_path}")

    with open(raw_path, "rb") as f_raw, open(result_path, "rb") as f_result:
        files = {
            "raw_image": (os.path.basename(raw_path), f_raw, "image/jpeg"),
            "result_image": (os.path.basename(result_path), f_result, "image/jpeg"),
        }

        data = {
            "detections_json": json.dumps(detections, ensure_ascii=False),
            "status": status,
            "summary_message": summary_message,
            "max_confidence": str(max_confidence),
        }

        response = requests.post(
            WEB_API_URL,
            files=files,
            data=data,
            timeout=60
        )

        print("web status:", response.status_code)
        print("web response:", response.text)

        response.raise_for_status()
        return response.json()


def publish_mqtt(case_id, target_info):
    payload = {
        "case_id": case_id,
        "x": target_info["x"],
        "y": target_info["y"],
        "w": target_info["w"],
        "h": target_info["h"],
        "class_name": target_info["class_name"],
        "confidence": target_info["confidence"],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    mqtt_client.publish(
        MQTT_TOPIC,
        json.dumps(payload, ensure_ascii=False),
        qos=1,
        retain=False
    )

    print("MQTT sent:", payload)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("เปิดกล้องไม่ได้")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Camera opened: index={CAMERA_INDEX}")
    print(f"Requested resolution: {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"Actual resolution: {int(actual_width)}x{int(actual_height)}")
    print(f"Requested FPS: {CAMERA_FPS}")
    print(f"Actual camera FPS: {actual_fps:.2f}")
    print(f"Process every N frames: {PROCESS_EVERY_N_FRAMES}")

    last_sent_time = 0
    frame_count = 0
    fps_start_time = time.time()
    fps_frame_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("อ่านภาพจากกล้องไม่ได้")
                time.sleep(0.2)
                continue

            frame_count += 1

            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                continue

            results = model(frame)
            result = results[0]

            detections = extract_detection_details(result)

            target_info = extract_target_bbox_info(
                result=result,
                frame_shape=frame.shape,
                target_classes=DETECT_CLASSES,
                conf_threshold=CONF_THRESHOLD
            )

            plotted = result.plot()

            fps_frame_counter += 1
            elapsed = time.time() - fps_start_time

            if SHOW_FPS_LOG and elapsed >= 1.0:
                current_fps = fps_frame_counter / elapsed
                print(f"effective detect FPS: {current_fps:.2f}")
                fps_start_time = time.time()
                fps_frame_counter = 0

            print("detections:", detections)
            print("target_info:", target_info)

            now = time.time()

            if target_info is None:
                continue

            if now - last_sent_time < COOLDOWN_SECONDS:
                continue

            status = get_detection_status(detections)
            summary_message = build_summary_message(detections)

            raw_path, result_path = save_images(frame, plotted)

            print("sending to web...")
            print("raw_path:", raw_path)
            print("result_path:", result_path)
            print("status:", status)
            print("summary_message:", summary_message)

            try:
                web_response = send_to_web(
                    raw_path,
                    result_path,
                    detections,
                    status,
                    summary_message
                )

                print("web response:", web_response)

                case_id = web_response.get("case_id")

                publish_mqtt(case_id, target_info)

                last_sent_time = now

            except Exception as e:
                print("send_to_web/publish error:", e)

    finally:
        cap.release()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()


if __name__ == "__main__":
    main()