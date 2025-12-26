from fastapi import FastAPI, WebSocket, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import threading
import uvicorn
import hand_tracking_rabbitmq
import pika
import cv2
import numpy as np
import base64
import os

app = FastAPI()

# ربط ملفات الواجهة (frontend) كمجلد static
frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../frontend"))
app.mount("/static", StaticFiles(directory=frontend_path), name="static")

@app.get("/")
async def root():
    """الصفحة الرئيسية"""
    return FileResponse(os.path.join(frontend_path, "index.html"))

hand_tracking_rabbitmq.connected_clients = []

from fastapi import UploadFile, File

@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    """ارسل الفيديو إلى RabbitMQ فريم فريم"""
    # إعادة تعيين متغيرات التتبع
    hand_tracking_rabbitmq.reset_tracking()
    
    contents = await file.read()
    connection = pika.BlockingConnection(pika.ConnectionParameters('localhost'))
    channel = connection.channel()
    channel.queue_declare(queue='video_frames')
    
    # مسح أي فريمات قديمة في الـ queue
    channel.queue_purge(queue='video_frames')

    temp_path = "temp_video.mp4"
    with open(temp_path, "wb") as f:
        f.write(contents)

    cap = cv2.VideoCapture(temp_path)
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"Video ended, total frames sent: {frame_count}")
            channel.basic_publish(exchange='', routing_key='video_frames', body=b"END")
            break
        _, buffer = cv2.imencode('.jpg', frame)
        jpg_as_text = base64.b64encode(buffer)
        channel.basic_publish(exchange='', routing_key='video_frames', body=jpg_as_text)
        frame_count += 1
        if frame_count % 30 == 0:  # Print every 30 frames
            print(f"Sent {frame_count} frames to queue")
    cap.release()
    connection.close()
    return {"status": "ok"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    hand_tracking_rabbitmq.connected_clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except:
        hand_tracking_rabbitmq.connected_clients.remove(websocket)


def start_fastapi():
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    # إعادة تعيين المتغيرات ومسح الـ queue عند بدء المشروع
    hand_tracking_rabbitmq.reset_tracking()
    connection = pika.BlockingConnection(pika.ConnectionParameters('localhost'))
    channel = connection.channel()
    channel.queue_declare(queue='video_frames')
    channel.queue_purge(queue='video_frames')  # مسح أي فريمات قديمة
    connection.close()
    
    # شغل RabbitMQ consumer في Thread منفصل
    threading.Thread(target=hand_tracking_rabbitmq.start, daemon=True).start()
    # شغل FastAPI
    start_fastapi()
