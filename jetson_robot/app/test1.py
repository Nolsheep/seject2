import os
import json
import time
import cv2
import requests
from ultralytics import YOLO
import paho.mqtt.client as mqtt

# ----------------------------
# MODEL / WEB
# ----------------------------
MODEL_PATH = "/home/nolsheep/pjrobotic/deployment/jetson_robot/model/best.pt"

WEB_API_URL = "https://firedetect-production.up.railway.app/api/robot_detect"

# ----------------------------
# CAMERA
# ----------------------------
CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 15

# ----------------------------
# MQTT
# ----------------------------
# IP ของ Jetson Main
MQTT_BROKER = "10.240.210.163"

MQTT_PORT = 1883
MQTT_TOPIC = "fire/alert"

# ----------------------------
# OUTPUT
# ----------------------------
BASE_OUTPUT_DIR = "/home/nolsheep/pjrobotic/deployment/jetson_robot/output"

RAW_DIR = os.path.join(BASE_OUTPUT_DIR, "raw")
RESULT_DIR = os.path.join(BASE_OUTPUT_DIR, "result")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ----------------------------
# MODEL
# ----------------------------
model = YOLO(MODEL_PATH, task="detect")

mqtt_client = None


# =========================================================
# MQTT
# =========================================================
def setup_mqtt():
    global mqtt_client

    try:
        client = mqtt.Client(protocol=mqtt.MQTTv311)

        client.on_connect = on_connect
        client.on_message = on_message

        client.connect(MQTT_BROKER, MQTT_PORT, 60)

        client.loop_start()

        print(f"MQTT connected: {MQTT_BROKER}:{MQTT_PORT}")

        mqtt_client = client

        return True

    except Exception as e:
        print("MQTT connect error:", e)
        mqtt_client = None
        return False


def on_connect(client, userdata, flags, rc):
    print("MQTT on_connect rc:", rc)

    client.subscribe(MQTT_TOPIC)

    print("Subscribed topic:", MQTT_TOPIC)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())

        print("\n=== MQTT RECEIVED ===")
        print(payload)

        process_robot_event(payload)

    except Exception as e:
        print("MQTT message error:", e)


# =========================================================
# DETECTION
# =========================================================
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
        return "ไม่พบวัตถุ"

    names = [d["class_name"].lower() for d in detections]

    has_fire = "fire" in names
    has_smoke = "smoke" in names

    if has_fire and has_smoke:
        return "พบไฟและควัน"

    elif has_fire:
        return "พบไฟ"

    elif has_smoke:
        return "พบควัน"

    return "พบวัตถุอื่น"


def build_summary_message(detections):

    if not detections:
        return "robot ไม่พบ object"

    total = len(detections)

    unique_classes = sorted(
        set(d["class_name"] for d in detections)
    )

    max_conf = max(d["confidence"] for d in detections)

    return (
        f"robot detect {total} object | "
        f"class: {', '.join(unique_classes)} | "
        f"max_conf: {max_conf}%"
    )


# =========================================================
# SAVE IMAGE
# =========================================================
def save_images(frame, plotted_frame):

    ts = time.strftime("%Y%m%d_%H%M%S")

    raw_filename = f"robot_raw_{ts}.jpg"
    result_filename = f"robot_result_{ts}.jpg"

    raw_path = os.path.join(RAW_DIR, raw_filename)
    result_path = os.path.join(RESULT_DIR, result_filename)

    raw_ok = cv2.imwrite(raw_path, frame)
    result_ok = cv2.imwrite(result_path, plotted_frame)

    print("\n=== ROBOT SAVE DEBUG ===")
    print("raw_path:", raw_path)
    print("result_path:", result_path)

    if not raw_ok:
        raise RuntimeError(f"save raw failed: {raw_path}")

    if not result_ok:
        raise RuntimeError(f"save result failed: {result_path}")

    return raw_path, result_path


# =========================================================
# SEND TO WEB
# =========================================================
def send_robot_result_to_web(
    case_id,
    raw_path,
    result_path,
    detections,
    status,
    summary_message
):

    max_confidence = max(
        [d["confidence"] for d in detections],
        default=0
    )

    with open(raw_path, "rb") as f_raw, open(result_path, "rb") as f_result:

        files = {
            "raw_image": (
                os.path.basename(raw_path),
                f_raw,
                "image/jpeg"
            ),

            "result_image": (
                os.path.basename(result_path),
                f_result,
                "image/jpeg"
            ),
        }

        data = {
            "case_id": str(case_id),

            "detections_json": json.dumps(
                detections,
                ensure_ascii=False
            ),

            "status": status,

            "summary_message": summary_message,

            "max_confidence": str(max_confidence),
        }

        print("\n=== ROBOT SEND WEB DEBUG ===")
        print("WEB_API_URL:", WEB_API_URL)
        print("case_id:", case_id)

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


# =========================================================
# MAIN PROCESS
# =========================================================
def process_robot_event(payload):

    case_id = payload.get("case_id")

    x = payload.get("x")
    y = payload.get("y")

    timestamp = payload.get("timestamp")

    print("\n=== ROBOT EVENT ===")
    print("case_id:", case_id)
    print("x:", x)
    print("y:", y)
    print("timestamp:", timestamp)

    # --------------------------------
    # TODO:
    # ใส่ code ควบคุมหุ่นยนต์ตรงนี้
    # --------------------------------

    print("robot moving...")
    time.sleep(2)

    print("robot arrived")

    # --------------------------------
    # CAPTURE IMAGE
    # --------------------------------
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("robot camera open failed")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    ret, frame = cap.read()

    cap.release()

    if not ret:
        raise RuntimeError("robot capture failed")

    # --------------------------------
    # DETECT
    # --------------------------------
    results = model(frame)

    result = results[0]

    detections = extract_detection_details(result)

    status = get_detection_status(detections)

    summary_message = build_summary_message(detections)

    plotted = result.plot()

    print("robot detections:", detections)

    # --------------------------------
    # SAVE
    # --------------------------------
    raw_path, result_path = save_images(
        frame,
        plotted
    )

    # --------------------------------
    # SEND WEB
    # --------------------------------
    try:

        web_response = send_robot_result_to_web(
            case_id,
            raw_path,
            result_path,
            detections,
            status,
            summary_message
        )

        print("robot web response:", web_response)

    except Exception as e:
        print("robot send web error:", e)


# =========================================================
# MAIN
# =========================================================
def main():

    mqtt_ok = setup_mqtt()

    if not mqtt_ok:
        print("MQTT setup failed")

    print("\nRobot listener ready")

    try:
        while True:
            time.sleep(1)

    finally:

        if mqtt_client is not None:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()


if __name__ == "__main__":
    main()