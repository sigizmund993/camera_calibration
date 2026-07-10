import os
import time
from flask import Flask, render_template_string, Response, jsonify, request
import cv2
import numpy as np
from picamera2 import Picamera2

app = Flask(__name__)

# === 1. ИМПОРТ МАТРИЦ ИЗ ФАЙЛОВ ===
PARAMS_FILE = 'camera_params_fisheye.npz'
HOMOGRAPHY_FILE = 'homography_matrix.npy'  # Приподнятая гомография под высоту мяча

if not os.path.exists(PARAMS_FILE) or not os.path.exists(HOMOGRAPHY_FILE):
    print("❌ Ошибка: Не найдены файлы матриц!")
    print(f"Убедитесь, что в папке лежат {PARAMS_FILE} и {HOMOGRAPHY_FILE}")
    exit()

print("Импорт матриц из файлов...")
with np.load(PARAMS_FILE) as data:
    mtx = data['mtx']
    dist = data['dist']
H_mat = np.load(HOMOGRAPHY_FILE)

# Конфигурация разрешения
h, w = 960, 1280
balance = 0.0 

# === 2. МГНОВЕННЫЙ СПРАВОЧНИК (LUT) НА NUMPY ===
print("Генерация координатного справочника (LUT) в памяти...")
start_lut = time.perf_counter()

# Создаем сетку пикселей кадра
grid_y, grid_x = np.mgrid[0:h, 0:w]
distorted_pts = np.stack((grid_x, grid_y), axis=-1).astype(np.float32).reshape(-1, 1, 2)

# Выпрямляем всю сетку точек через Fisheye
new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(mtx, dist, (w, h), np.eye(3), balance=balance)
mapx, mapy = cv2.fisheye.initUndistortRectifyMap(mtx, dist, np.eye(3), new_K, (w, h), cv2.CV_32FC1)
undist_pts = cv2.fisheye.undistortPoints(distorted_pts, mtx, dist, R=np.eye(3), P=new_K).reshape(-1, 2)

# Переводим в метры через гомографии (Dot Product в NumPy)
# Берем количество строк (точек) напрямую через первый элемент кортежа shape[0]
ones = np.ones((undist_pts.shape[0], 1), dtype=np.float32)


homog_pts = np.hstack((undist_pts, ones))
real_pts_raw = np.dot(H_mat, homog_pts.T).T

# Формируем итоговые 2D-карты X и Y в метрах
LUT_X = (real_pts_raw[:, 0] / real_pts_raw[:, 2]).reshape(h, w)
LUT_Y = (real_pts_raw[:, 1] / real_pts_raw[:, 2]).reshape(h, w)

print(f"✅ Справочник NumPy готов за {(time.perf_counter() - start_lut):.3f} сек!")

# Глобальные переменные для хранения кликов и отрисовки маркеров
last_click_distorted = None   # (u, v)
last_click_undistorted = None # (u', v')
real_coords_str = "Кликните на левое видео для замера"

def get_undistorted_pixel(u, v):
    src_pt = np.array([[[u, v]]], dtype=np.float32)
    undist_pt = cv2.fisheye.undistortPoints(src_pt, mtx, dist, R=np.eye(3), P=new_K).reshape(-1)
    return int(undist_pt), int(undist_pt)

# === 3. ЗАПУСК КАМЕРЫ НА RPi 5 ===
print("Инициализация камеры RPi 5 (1280x960)...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (w, h)})
picam2.configure(config)
picam2.start()

# Веб-интерфейс
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RPi 5 LUT Homography Tracker</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; background: #1a1a1a; color: #fff; margin: 0; padding: 20px; text-align: center; }
        h1 { margin-bottom: 5px; font-size: 24px; color: #007bff; }
        #coords-display { font-size: 28px; font-weight: bold; color: #ffc107; margin: 15px 0; background: #252525; display: inline-block; padding: 10px 20px; border-radius: 8px; border: 1px solid #444; min-width: 400px; }
        .grid-container { display: grid; grid-template-columns: repeat(auto-fit, minmax(45%, 1fr)); gap: 20px; max-width: 1600px; margin: 0 auto; }
        .stream-box { background: #252525; border: 3px solid #3b3b3b; border-radius: 12px; padding: 10px; position: relative; }
        .stream-box h2 { font-size: 16px; margin: 0 0 10px 0; color: #ccc; }
        img { width: 100%; height: auto; display: block; border-radius: 6px; cursor: crosshair; background: #000; }
    </style>
</head>
<body>
    <h1>Ультрабыстрый NumPy-трекинг координат мяча</h1>
    <div id="coords-display">{{ coords_text }}</div>
    
    <div class="grid-container">
        <div class="stream-box">
            <h2>1. Исходный поток (Рыбий глаз — Кликните сюда)</h2>
            <img id="distortedView" src="/video_feed_original" onclick="handleClick(event)">
        </div>
        <div class="stream-box">
            <h2>2. Выпрямленный поток (На высоте радиуса мяча)</h2>
            <img src="/video_feed_undistorted">
        </div>
    </div>

    <script>
        function handleClick(event) {
            const img = document.getElementById('distortedView');
            const rect = img.getBoundingClientRect();
            
            const relativeX = (event.clientX - rect.left) / rect.width;
            const relativeY = (event.clientY - rect.top) / rect.height;
            
            const u = Math.round(relativeX * 1280);
            const v = Math.round(relativeY * 960);
            
            fetch(`/click?u=${u}&v=${v}`)
                .then(response => response.json())
                .then(data => {
                    document.getElementById('coords-display').innerText = data.result;
                });
        }
        
        setInterval(() => {
            fetch('/get_current_coords')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('coords-display').innerText = data.result;
                });
        }, 300);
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
            
            # --- СЧЕТЧИК ВРЕМЕНИ ВЫПРЯМЛЕНИЯ СТАРТ ---
            start_time = time.perf_counter()
            
            # На лету применяем готовую карту выпрямления
            undistorted = cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR)
            
            # --- СЧЕТЧИК ВРЕМЕНИ ВЫПРЯМЛЕНИЯ КОНЕЦ ---
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            
            if last_click_undistorted is not None:
                cv2.drawMarker(undistorted, last_click_undistorted, (0, 255, 0), cv2.MARKER_CROSS, 25, 3)
                
            # Накладываем текст со временем обработки на правый кадр
            time_text = f"Undistort time: {elapsed_ms:.2f} ms"
            cv2.putText(
                undistorted, 
                time_text, 
                (30, 50),                      # Позиция текста (X, Y)
                cv2.FONT_HERSHEY_SIMPLEX,      # Шрифт
                1.2,                           # Масштаб
                (0, 255, 0),                   # Цвет (Ярко-зеленый)
                3,                             # Толщина
                cv2.LINE_AA                    # Сглаживание
            )
            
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
    u = max(0, min(int(request.args.get('u', 0)), w - 1))
    v = max(0, min(int(request.args.get('v', 0)), h - 1))
    
    last_click_distorted = (u, v)
    
    # Мгновенное извлечение реальных координат из LUT-справочника NumPy (наносекунды)
    real_x = LUT_X[v, u]
    real_y = LUT_Y[v, u]
    
    last_click_undistorted = get_undistorted_pixel(u, v)
    
    real_coords_str = f"Позиция мяча: X = {real_x:.3f} м, Y = {real_y:.3f} м"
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
