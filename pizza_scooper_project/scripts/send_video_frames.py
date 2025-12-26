import cv2
import pika
import base64

def send_to_rabbitmq(video_path):
    connection = pika.BlockingConnection(pika.ConnectionParameters('localhost'))
    channel = connection.channel()
    channel.queue_declare(queue='video_frames')

    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            channel.basic_publish(exchange='', routing_key='video_frames', body=b"END")
            break

        _, buffer = cv2.imencode('.jpg', frame)
        jpg_as_text = base64.b64encode(buffer)
        channel.basic_publish(exchange='', routing_key='video_frames', body=jpg_as_text)

    cap.release()
    connection.close()
