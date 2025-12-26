import cv2
import pika
import base64
import json
import numpy as np
from ultralytics import YOLO
from hand_reid import HandReID
import asyncio
import threading

# قائمة عملاء WebSocket المتصلين
connected_clients = []

# تحميل النموذج و ROI
model = YOLO(r"C:\Users\ZBOOK\OneDrive\Desktop\pizza_scooper_project\models\yolo12m-v2.pt")
protein_roi = json.load(open(r"C:\Users\ZBOOK\OneDrive\Desktop\pizza_scooper_project\rois\protein_roi.json"))['protein_roi']

roi_poly = np.array([
    [protein_roi['x1'], protein_roi['y1']],
    [protein_roi['x2'], protein_roi['y1']],
    [protein_roi['x2'], protein_roi['y2']],
    [protein_roi['x1'], protein_roi['y2']]
], np.int32)

reid = HandReID(max_lost_frames=60, distance_threshold=250, feature_threshold=0.35)

hand_tracks = {}
reported = set()
violation_count = 0

def reset_tracking():
    """إعادة تعيين جميع متغيرات التتبع عند بدء فيديو جديد"""
    global hand_tracks, reported, violation_count
    hand_tracks = {}
    reported = set()
    violation_count = 0

# إعداد RabbitMQ (سيتم تهيئتها في start())
connection = None
channel = None

# إنشاء event loop منفصل للتعامل مع async functions
loop = None
loop_thread = None

def start_event_loop():
    """بدء event loop في thread منفصل"""
    global loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_forever()

def init_loop():
    """تهيئة event loop"""
    global loop_thread
    if loop_thread is None or not loop_thread.is_alive():
        loop_thread = threading.Thread(target=start_event_loop, daemon=True)
        loop_thread.start()
        # انتظر قليلاً حتى يبدأ الـ loop
        import time
        time.sleep(0.1)

async def send_to_clients(frame, violation_count):
    """إرسال الفريم لكل عملاء WebSocket"""
    _, buffer = cv2.imencode('.jpg', frame)
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
    data = {"frame": jpg_as_text, "violations": violation_count}
    for ws in connected_clients.copy():
        try:
            await ws.send_json(data)
        except:
            # إزالة العميل إذا تم قطع الاتصال
            if ws in connected_clients:
                connected_clients.remove(ws)


def callback(ch, method, properties, body):
    global channel
    global violation_count
    if body == b"END":
        print("Video processing ended")
        # لا توقف الـ consumer، فقط ارجع عشان يستمر في الاستماع لفريمات جديدة
        return

    print(f"Processing frame, queue size: {method.delivery_tag}")
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(body), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        print("Failed to decode frame")
        return

    # تتبع الأجسام باستخدام YOLO
    results = model.track(frame, persist=True, tracker='bytetrack.yaml', conf=0.3, verbose=False)
    pizza_polys = []
    scooper_centers = []

    for r in results:
        if r.boxes.id is None:
            continue
        for box, cls, yid in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.id):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            name = r.names[int(cls)]

            if name == "pizza":
                pizza_polys.append(np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], np.int32))
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            elif name == "scooper":
                scooper_centers.append((cx,cy))
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            elif name == "hand":
                tid = reid.update(frame, int(yid), box, (cx,cy))
                if tid not in hand_tracks:
                    hand_tracks[tid] = {
                        "entered": False,
                        "left_roi": False,
                        "touched_pizza": False,
                        "safe_with_scooper": False
                    }

                inside_roi = cv2.pointPolygonTest(roi_poly, (cx,cy), False) >= 0
                if inside_roi:
                    hand_tracks[tid]["entered"] = True
                if hand_tracks[tid]["entered"] and not inside_roi:
                    hand_tracks[tid]["left_roi"] = True
                if hand_tracks[tid]["left_roi"]:
                    for pizza in pizza_polys:
                        if cv2.pointPolygonTest(pizza,(cx,cy),False) >= 0:
                            hand_tracks[tid]["touched_pizza"] = True
                for sx,sy in scooper_centers:
                    if np.hypot(cx-sx, cy-sy) < 80:
                        hand_tracks[tid]["safe_with_scooper"] = True

                color = (0,255,0)
                if (hand_tracks[tid]["entered"] and hand_tracks[tid]["left_roi"] and 
                    hand_tracks[tid]["touched_pizza"] and not hand_tracks[tid]["safe_with_scooper"]):
                    color = (0,0,255)
                    if tid not in reported:
                        violation_count += 1
                        reported.add(tid)

                cv2.rectangle(frame,(x1,y1),(x2,y2),color,3)
                cv2.putText(frame,f"{name}-{tid}",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

    reid.cleanup()
    cv2.polylines(frame,[roi_poly],True,(255,0,0),2)
    cv2.putText(frame,f"Violations: {violation_count}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    print(f"Violations: {violation_count}")

    # أرسل الفريم عبر WebSocket لكل الكلاينتس
    print(f"Sending frame to {len(connected_clients)} clients")
    init_loop()
    if loop is not None:
        asyncio.run_coroutine_threadsafe(send_to_clients(frame, violation_count), loop)
    else:
        print("ERROR: Event loop not initialized!")


def start():
    """ابدأ الاستماع لـ RabbitMQ"""
    global connection, channel
    print("Starting RabbitMQ consumer...")
    while True:
        try:
            connection = pika.BlockingConnection(pika.ConnectionParameters('localhost'))
            channel = connection.channel()
            channel.queue_declare(queue='video_frames')
            print("RabbitMQ consumer started, waiting for frames...")
            channel.basic_consume(queue='video_frames', on_message_callback=callback, auto_ack=True)
            channel.start_consuming()
        except KeyboardInterrupt:
            if channel:
                channel.stop_consuming()
            if connection:
                connection.close()
            break
        except Exception as e:
            print(f"Error in consumer: {e}")
            import traceback
            traceback.print_exc()
            import time
            time.sleep(1)
            # إعادة الاتصال
            try:
                if connection:
                    connection.close()
            except:
                pass
