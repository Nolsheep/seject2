def extract_target_bbox_info(result, frame_shape, target_classes, conf_threshold):
    """
    Extract best target bbox info from YOLO result.

    Return:
    {
        "x": normalized center x,
        "y": normalized center y,
        "w": normalized bbox width,
        "h": normalized bbox height,
        "class_name": class name,
        "confidence": confidence 0-100
    }
    """

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    frame_h, frame_w = frame_shape[:2]

    best_target = None
    best_conf = 0.0

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = result.names[cls_id].lower()

        if class_name not in target_classes:
            continue

        if conf < conf_threshold:
            continue

        if conf > best_conf:
            x1, y1, x2, y2 = box.xyxy[0]

            x1 = float(x1)
            y1 = float(y1)
            x2 = float(x2)
            y2 = float(y2)

            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0

            box_w = x2 - x1
            box_h = y2 - y1

            best_target = {
                "x": round(center_x / frame_w, 4),
                "y": round(center_y / frame_h, 4),
                "w": round(box_w / frame_w, 4),
                "h": round(box_h / frame_h, 4),
                "class_name": class_name,
                "confidence": round(conf * 100, 2)
            }

            best_conf = conf

    return best_target