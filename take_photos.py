import os
import time
from flask import Flask, render_template_string, Response, jsonify
import cv2
from picamera2 import Picamera2

app = Flask(__name__)

# Создаем папку для калибровочных снимков, если её нет
SAVE_DIR = "calibration_images"
os.makedirs(SAVE_DIR, exist_ok=True)

# Инициализируем камеру через Picamera2 с нужным разрешением
picam2 = Picamera2()
# Настраиваем конфигурацию для превью
config = picam2.create_preview_configuration(main={"size": (1280, 960)})
picam2.configure(config)
picam2.start()

# HTML-шаблон для веб-интерфейса (встроен прямо в скрипт для простоты)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RPi 5 Camera Calibration</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; text-align: center; background: #222; color: #fff; margin: 0; padding: 20px; }
        h1 { margin-bottom: 10px; }
        .container { max-width: 1300px; margin: 0 auto; }
        img { width: 100%; max-width: 800px; border: 3px solid #555; border-radius: 8px; background: #000; }
        .controls { margin-top: 20px; }
        button { font-size: 18px; padding: 12px 24px; border: none; background: #007bff; color: white; border-radius: 5px; cursor: pointer; transition: 0.2s; }
        button:hover { background: #0056b3; }
        button:disabled { background: #555; cursor: not-allowed; }
        #timer { font-size: 48px; font-weight: bold; color: #ffc107; margin-top: 15px; height: 60px; }
        #status { font-size: 16px; color: #28a745; margin-top: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Калибровка камеры RPi 5 (1280x960)</h1>
        <div><img src="/video_feed"></div>
        <div class="controls">
            <button id="snapBtn" onclick="startCountdown()">Сделать снимок (5с таймер)</button>
            <div id="timer"></div>
            <div id="status"></div>
        </div>
    </div>

    <script>
        function startCountdown() {
            let btn = document.getElementById('snapBtn');
            let timerDiv = document.getElementById('timer');
            let statusDiv = document.getElementById('status');
            let timeLeft = 5;
            
            btn.disabled = true;
            statusDiv.innerText = "";
            timerDiv.innerText = timeLeft;

            let countdown = setInterval(() => {
                timeLeft--;
                if (timeLeft <= 0) {
                    clearInterval(countdown);
                    timerDiv.innerText = "📸 СЪЕМКА!";
                    
                    // Отправляем запрос на сервер для сохранения кадра
                    fetch('/capture')
                        .then(response => response.json())
                        .then(data => {
                            statusDiv.innerText = "Сохранено: " + data.filename;
                            setTimeout(() => { timerDiv.innerText = ""; btn.disabled = false; }, 1500);
                        })
                        .catch(err => {
                            statusDiv.innerText = "Ошибка сохранения!";
                            btn.disabled = false;
                        });
                } else {
                    timerDiv.innerText = timeLeft;
                }
            }, 1000);
        }
    </script>
</body>
</html>
"""

def generate_frames():
    """Генератор видеопотока для веб-страницы."""
    while True:
        # Захватываем массив кадра из Picamera2
        frame = picam2.capture_array()
        if frame is not None:
            # Превращаем RGB в BGR для OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            # Кодируем в JPEG
            ret, buffer = cv2.imencode('.jpg', frame_bgr)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)  # Ограничение ~30 FPS для стабильности

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/capture')
def capture():
    """Эндпоинт, который вызывается по истечении таймера фронтенда."""
    frame = picam2.capture_array()
    if frame is not None:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        filename = f"calib_{int(time.time())}.jpg"
        filepath = os.path.join(SAVE_DIR, filename)
        cv2.imwrite(filepath, frame_bgr)
        return jsonify({"status": "success", "filename": filename})
    return jsonify({"status": "error"}), 500

if __name__ == '__main__':
    try:
        # Запуск сервера. Доступен по IP-адресу малинки на порту 5000
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    finally:
        picam2.stop()
