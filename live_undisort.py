import os
import time
from flask import Flask, render_template_string, Response, jsonify, request
import cv2
import numpy as np
from picamera2 import Picamera2

app = Flask(__name__)

# === 1. ЗАГРУЗКА ПАРАМЕТРОВ КАЛИБРОВКИ И ГОМОГРАФИИ ===
PARAMS_FILE = 'camera_params_fisheye.npz'
HOMOGRAPHY_FILE = 'homography_matrix.npy'

if not os.path.exists(PARAMS_FILE) or not os.path.exists(HOMOGRAPHY_FILE):
    print("❌ Ошибка: Не найдены файлы camera_params_fisheye.npz или homography_matrix.npy!")
    print("Убедитесь, что вы запустили скрипты калибровки линзы и гомографии точек.")
    exit()

print("Загрузка параметров...")
with np.load(PARAMS_FILE) as data:
    mtx = data['mtx']
    dist = data['dist']
H_mat = np.load(HOMOGRAPHY_FILE)

# === 2. НАСТРОЙКА ОПТИМИЗАЦИИ FISHEYE ===
h, w = 960, 1280
balance = 0.0 

new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(mtx, dist, (w, h), np.eye(3), balance=balance)
mapx, mapy = cv2.fisheye.initUndistortRectifyMap(mtx, dist, np.eye(3), new_K, (w, h), cv2.CV_32FC1)

# Глобальные переменные для хранения последней кликнутой точки
last_click_distorted = None   # (u, v)
last_click_undistorted = None # (u', v')
real_coords_str = "Кликните на левое видео"

# === 3. ФУНКЦИЯ ПЕРЕВОДА ИСКАЖЕННЫХ ПИКСЕЛЕЙ В МЕТРЫ ===
def get_real_coordinates(u_dist, v_dist):
    """
    Принимает пиксель с искаженного кадра, выпрямляет его координату 
    и перемножает с матрицей гомографии для получения метров.
    """
    # Шаг 1: Выпрямляем координату точки (без выпрямления всей картинки)
    src_pt = np.array([[[u_dist, v_dist]]], dtype=np.float32)
    # Функция возвращает нормализованные координаты, поэтому проецируем их на новую матрицу new_K
    undist_pt = cv2.fisheye.undistortPoints(src_pt, mtx, dist, R=np.eye(3), P=new_K)
    u_undist, v_undist = undist_pt[0][0][0], undist_pt[0][0][1]
    
    # Шаг 2: Чистая математика гомографии (перемножение матриц)
    # Формируем однородный вектор [u', v', 1]
    pixel_vector = np.array([u_undist, v_undist, 1.0], dtype=np.float32).reshape(3, 1)
    real_vector = np.dot(H_mat, pixel_vector)
    
    # Делим на масштабный коэффициент W
    w_scale = real_vector[2][0]
    if abs(w_scale) < 1e-6:
        return (u_undist, v_undist), (0.0, 0.0)
        
    x_real = real_vector[0][0] / w_scale
    y_real = real_vector[1][0] / w_scale
    
    return (int(u_undist), int(v_undist)), (round(x_real, 3), round(y_real, 3))

# === 4. ЗАПУСК КАМЕРЫ НА RPi 5 ===
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (w, h)})
picam2.configure(config)
picam2.start()

# HTML-шаблон с поддержкой кликов (масштабирование под размер экрана учитывается в JS)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RPi 5 Homography Clicker</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; background: #1a1a1a; color: #fff; margin: 0; padding: 20px; text-align: center; }
        h1 { margin-bottom: 5px; font-size: 24px; color: #007bff; }
        #coords-display { font-size: 28px; font-weight: bold; color: #ffc107; margin: 15px 0; background: #252525; display: inline-block; padding: 10px 20px; border-radius: 8px; border: 1px solid #444; }
        .grid-container { display: grid; grid-template-columns: repeat(auto-fit, minmax(45%, 1fr)); gap: 20px; max-width: 1600px; margin: 0 auto; }
        .stream-box { background: #252525; border: 3px solid #3b3b3b; border-radius: 12px; padding: 10px; position: relative; }
        .stream-box h2 { font-size: 16px; margin: 0 0 10px 0; color: #ccc; }
        img { width: 100%; height: auto; display: block; border-radius: 6px; cursor: crosshair; }
    </style>
</head>
<body>
    <h1>Измерение координат в реальном времени</h1>
    <div id="coords-display">{{ coords_text }}</div>
    
    <div class="grid-container">
        <div class="stream-box">
            <h2>1. Исходный поток (Кликните сюда)</h2>
            <img id="distortedView" src="/video_feed_original" onclick="handleClick(event)">
        </div>
        <div class="stream-box">
            <h2>2. Выпрямленный поток (Точка сместится сюда)</h2>
            <img src="/video_feed_undistorted">
        </div>
    </div>

    <script>
        function handleClick(event) {
            const img = document.getElementById('distortedView');
            const rect = img.getBoundingClientRect();
            
            // Получаем относительные координаты клика на экране (от 0 до 1)
            const relativeX = (event.clientX - rect.left) / rect.width;
            const relativeY = (event.clientY - rect.top) / rect.height;
            
            // Переводим в реальные пиксели матрицы камеры (1280x960)
            const u = Math.round(relativeX * 1280);
            const v = Math.round(relativeY * 960);
            
            // Отправляем координаты клика на сервер RPi 5
            fetch(`/click?u=${u}&v=${v}`)
                .then(response => response.json())
                .then(data => {
                    document.getElementById('coords-display').innerText = data.result;
                });
        }
        
        // Регулярно обновляем текстовое поле координат (на случай если открыто несколько вкладок)
        setInterval(() => {
            fetch('/get_current_coords')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('coords-display').innerText = data.result;
                });
        }, 500);
    </script>
</body>
</html>
"""

def generate_original_frames():
    global last_click_distorted
    while True:
        frame_rgb = picam2.capture_array()
        if frame_rgb is not None:
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            # Если был клик, рисуем прицел на искаженном кадре
            if last_click_distorted is not None:
                cv2.drawMarker(frame, last_click_distorted, (0, 0, 255), cv2.MARKER_CROSS, 25, 3)
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.033)

def generate_undistorted_frames():
    global last_click_undistorted
    while True:
        frame_rgb = picam2.capture_array()
        if frame_rgb is not None:
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            undistorted = cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR)
            # Если был клик, рисуем прицел на выпрямленном кадре
            if last_click_undistorted is not None:
                cv2.drawMarker(undistorted, last_click_undistorted, (0, 255, 0), cv2.MARKER_CROSS, 25, 3)
            ret, buffer = cv2.imencode('.jpg', undistorted)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.033)

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, coords_text=real_coords_str)

@app.route('/click')
def click():
    global last_click_distorted, last_click_undistorted, real_coords_str
    u = int(request.args.get('u', 0))
    v = int(request.args.get('v', 0))
    
    last_click_distorted = (u, v)
    
    # Пересчитываем точку в метры через Fisheye-Undistort и Гомографию
    undist_pt, real_m = get_real_coordinates(u, v)
    last_click_undistorted = undist_pt
    
    real_coords_str = f"Координаты на полу: X = {real_m[0]} м, Y = {real_m[1]} м"
    return jsonify({"status": "ok", "result": real_coords_str})

@app.route('/get_current_coords')
def get_current_coords():
    return jsonify({"result": real_coords_str})

@app.route('/video_feed_original')
def video_feed_original():
    return Response(generate_original_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed_undistorted')
def video_feed_undistorted():
    return Response(generate_undistorted_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    finally:
        picam2.stop()
