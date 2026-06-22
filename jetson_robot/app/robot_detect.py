import os
import json
import time
import cv2
import requests
import paho.mqtt.client as mqtt
from ultralytics import YOLO

from bbox_utils import extract_target_bbox_info

# ----------------------------
# CONFIG
# ----------------------------
MODEL_PATH = "/home/nolsheep/pjrobotic/deployment/jetson_robot/model/best.pt"
WEB_API_URL = "https://firedetect-production.up.railway.app/api/robot_detect"

# ----------------------------
# MQTT NETWORK CONFIG
# ----------------------------
# ใส่ IP ของเครื่องที่รัน MQTT Broker จริง เช่น Jetson Main หรือเครื่องกลาง
MQTT_BROKER = "10.240.210.163"
MQTT_PORT = 1883

# รับ event จาก Main
MQTT_TOPIC_FIRE = "fire/alert"

# รับสัญญาณจากฝั่งล้อว่าไปถึงเป้าหมายแล้ว
MQTT_TOPIC_GOAL = "robot/goal_reached"

# ----------------------------
# CAMERA
# ----------------------------
CAMERA_INDEX = "/dev/video2"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 15
CAMERA_WARMUP_FRAMES = 5

# ----------------------------
# OUTPUT FOLDER
# ----------------------------
BASE_OUTPUT_DIR = "/home/nolsheep/pjrobotic/deployment/jetson_robot/output"
RAW_DIR = os.path.join(BASE_OUTPUT_DIR, "raw")
RESULT_DIR = os.path.join(BASE_OUTPUT_DIR, "result")

# ----------------------------
# DETECTION
# ----------------------------
DETECT_CLASSES = {"fire", "smoke"}
CONF_THRESHOLD = 0.50

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH, task="detect")

latest_fire_event = None
is_processing = False


# ----------------------------
# DETECTION HELPERS
# ----------------------------
def extract_detection_details(result):
    detections = []

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = result.names[cls_id]

        detections.append({
            "class_name": class_name,
            "confidence": round(conf * 100, 2)
        })

    return detections


def get_detection_status(detections):
    if not detections:
        return "ไม่พบวัตถุ"

    names = [d["class_name"].lower() for d in detections]

    if "fire" in names and "smoke" in names:
        return "พบไฟและควัน"
    elif "fire" in names:
        return "พบไฟ"
    elif "smoke" in names:
        return "พบควัน"

    return "พบวัตถุอื่น"


def build_summary_message(detections, target_info):
    if not detections:
        return "Robot ไม่พบวัตถุจากการตรวจซ้ำ"

    total_objects = len(detections)
    unique_classes = sorted(set(d["class_name"] for d in detections))
    max_conf = max(d["confidence"] for d in detections)

    if target_info is not None:
        bbox_text = (
            f"x={target_info['x']}, y={target_info['y']}, "
            f"w={target_info['w']}, h={target_info['h']}"
        )
    else:
        bbox_text = "ไม่พบ bbox ของ fire/smoke ที่ผ่าน threshold"

    return (
        f"Robot ตรวจพบ {total_objects} รายการ | "
        f"คลาสที่พบ: {', '.join(unique_classes)} | "
        f"confidence สูงสุด: {max_conf}% | "
        f"target_bbox: {bbox_text}"
    )


# ----------------------------
# SAVE IMAGE
# ----------------------------
def save_images(frame, plotted_frame):
    ts = time.strftime("%Y%m%d_%H%M%S")

    raw_path = os.path.join(RAW_DIR, f"robot_raw_{ts}.jpg")
    result_path = os.path.join(RESULT_DIR, f"robot_result_{ts}.jpg")

    raw_ok = cv2.imwrite(raw_path, frame)
    result_ok = cv2.imwrite(result_path, plotted_frame)

    print("\n=== ROBOT SAVE DEBUG ===")
    print("raw_path:", raw_path)
    print("result_path:", result_path)
    print("raw_ok:", raw_ok)
    print("result_ok:", result_ok)

    if not raw_ok:
        raise RuntimeError(f"save robot raw failed: {raw_path}")

    if not result_ok:
        raise RuntimeError(f"save robot result failed: {result_path}")

    return raw_path, result_path


# ----------------------------
# SEND TO WEB
# ----------------------------
def send_robot_result_to_web(
    case_id,
    raw_path,
    result_path,
    detections,
    status,
    summary_message
):
    max_confidence = max([d["confidence"] for d in detections], default=0)

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"raw_path not found: {raw_path}")

    if not os.path.exists(result_path):
        raise FileNotFoundError(f"result_path not found: {result_path}")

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
            "detections_json": json.dumps(detections, ensure_ascii=False),
            "status": status,
            "summary_message": summary_message,
            "max_confidence": str(max_confidence),
        }

        print("\n=== ROBOT SEND WEB DEBUG ===")
        print("WEB_API_URL:", WEB_API_URL)
        print("case_id:", case_id)
        print("raw file:", os.path.basename(raw_path))
        print("result file:", os.path.basename(result_path))
        print("status:", status)
        print("summary_message:", summary_message)
        print("max_confidence:", max_confidence)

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


# ----------------------------
# ROBOT LOGIC
# ----------------------------
def decide_direction(x):
    if x < 0.4:
        return "LEFT"
    elif x > 0.6:
        return "RIGHT"
    return "FORWARD"


def move_robot(x, y, w=None, h=None):
    direction = decide_direction(x)

    print("\n=== ROBOT MOVE COMMAND ===")
    print(f"target x={x:.4f}, y={y:.4f}")
    print("bbox w:", w)
    print("bbox h:", h)
    print("decision:", direction)

    # ตรงนี้คือ placeholder
    # ระบบล้อจริงควรรับ x,y,w,h ไปใช้ แล้วส่ง robot/goal_reached กลับมาเอง
    print("Waiting for wheel controller to move robot...")


# ----------------------------
# CAMERA
# ----------------------------
def capture_robot_image():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("เปิดกล้องไม่ได้")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    frame = None

    for _ in range(CAMERA_WARMUP_FRAMES):
        ret, temp = cap.read()
        if ret:
            frame = temp
        time.sleep(0.03)

    ret, final = cap.read()
    cap.release()

    if ret:
        frame = final

    if frame is None:
        raise RuntimeError("อ่านภาพไม่ได้")

    return frame


# ----------------------------
# PROCESS AFTER GOAL REACHED
# ----------------------------
def process_robot_case(payload):
    global is_processing

    if is_processing:
        print("Robot is processing. Ignore duplicate event.")
        return

    is_processing = True

    try:
        case_id = int(payload["case_id"])
        x = float(payload["x"])
        y = float(payload["y"])

        w = payload.get("w")
        h = payload.get("h")

        if w is not None:
            w = float(w)

        if h is not None:
            h = float(h)

        ts = payload.get("timestamp", "-")

    except Exception as e:
        print("invalid payload:", payload, e)
        is_processing = False
        return

    print("\n=== ROBOT VERIFY START ===")
    print("case_id:", case_id)
    print("x:", x)
    print("y:", y)
    print("w:", w)
    print("h:", h)
    print("time:", ts)

    try:
        frame = capture_robot_image()

        start = time.time()
        result = model(frame)[0]
        elapsed = time.time() - start

        print(f"[ROBOT] inference: {elapsed * 1000:.2f} ms")

        detections = extract_detection_details(result)

        target_info = extract_target_bbox_info(
            result=result,
            frame_shape=frame.shape,
            target_classes=DETECT_CLASSES,
            conf_threshold=CONF_THRESHOLD
        )

        plotted = result.plot()
        status = get_detection_status(detections)
        summary_message = build_summary_message(detections, target_info)

        print("[ROBOT] detections:", detections)
        print("[ROBOT] target_info:", target_info)
        print("[ROBOT] status:", status)

        raw_path, result_path = save_images(frame, plotted)

        res = send_robot_result_to_web(
            case_id=case_id,
            raw_path=raw_path,
            result_path=result_path,
            detections=detections,
            status=status,
            summary_message=summary_message
        )

        print("[ROBOT] web response:", res)

    except Exception as e:
        print("process_robot_case error:", e)

    finally:
        is_processing = False


# ----------------------------
# MQTT
# ----------------------------
def handle_fire_event(payload):
    global latest_fire_event

    try:
        case_id = payload.get("case_id")
        x = payload.get("x")
        y = payload.get("y")
        w = payload.get("w")
        h = payload.get("h")

        if case_id is None or x is None or y is None:
            print("invalid fire event. Need case_id, x, y.")
            return

        latest_fire_event = payload

        print("\n=== FIRE EVENT STORED ===")
        print("case_id:", case_id)
        print("x:", x)
        print("y:", y)
        print("w:", w)
        print("h:", h)
        print("Waiting for goal_reached = TRUE")

        move_robot(
            x=float(x),
            y=float(y),
            w=w,
            h=h
        )

    except Exception as e:
        print("handle_fire_event error:", e)


def handle_goal_reached(payload):
    global latest_fire_event

    value = payload.get("goal_reached")

    if value is True or str(value).lower() == "true":
        print("\n=== GOAL REACHED TRUE ===")

        if latest_fire_event is None:
            print("No fire event stored. Ignore goal_reached.")
            return

        process_robot_case(latest_fire_event)
        latest_fire_event = None

    else:
        print("goal_reached is not TRUE. Ignore.")
        print("payload:", payload)


def on_connect(client, userdata, flags, rc):
    print("MQTT connected:", rc)

    client.subscribe(MQTT_TOPIC_FIRE)
    client.subscribe(MQTT_TOPIC_GOAL)

    print("Subscribed:", MQTT_TOPIC_FIRE)
    print("Subscribed:", MQTT_TOPIC_GOAL)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
        topic = msg.topic

        print("\n=== MQTT RECEIVED ===")
        print("topic:", topic)
        print("payload:", payload)

        if topic == MQTT_TOPIC_FIRE:
            handle_fire_event(payload)

        elif topic == MQTT_TOPIC_GOAL:
            handle_goal_reached(payload)

        else:
            print("Unknown topic:", topic)

    except Exception as e:
        print("MQTT message error:", e)


# ----------------------------
# MAIN
# ----------------------------
def main():
    client = mqtt.Client(protocol=mqtt.MQTTv311)

    client.on_connect = on_connect
    client.on_message = on_message

    print("Connecting MQTT Network...")
    print("MQTT_BROKER:", MQTT_BROKER)
    print("MQTT_PORT:", MQTT_PORT)

    client.connect(MQTT_BROKER, MQTT_PORT, 60)

    print("Robot listener ready")
    print("Waiting fire/alert and robot/goal_reached")

    client.loop_forever()


if __name__ == "__main__":
    main()