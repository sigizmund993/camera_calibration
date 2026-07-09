import os
import glob
import cv2
import numpy as np

# === 1. НАСТРОЙКИ СЕТКИ ===
# Укажите количество ВНУТРЕННИХ углов вашей сетки (Ширина x Высота)
CHESSBOARD_SIZE = (8, 6) 
# Размер стороны одного квадрата в метрах (например, 25 мм = 0.025)
SQUARE_SIZE = 0.025  

# Критерии для субпиксельной точности
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

# Подготовка идеальных 3D-координат точек в реальном мире (Z = 0)
objp = np.zeros((1, CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[0, :, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = [] # 3D точки в реальном мире
imgpoints = [] # 2D точки на изображении

# Поиск картинок
images = glob.glob('calibration_images/*.jpg')
print(f"Найдено файлов для анализа: {len(images)}")

if len(images) == 0:
    print("❌ Ошибка: Папка 'calibration_images' пуста или не найдена!")
    exit()

gray_shape = None
successfully_parsed = 0

for fname in images:
    img = cv2.imread(fname)
    if img is None:
        continue
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray_shape is None:
        gray_shape = gray.shape[::-1]

    # Поиск углов шахматной доски
    ret, corners = cv2.findChessboardCorners(
        gray, 
        CHESSBOARD_SIZE, 
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_FILTER_QUADS
    )

    if ret:
        successfully_parsed += 1
        objpoints.append(objp)
        
        # Уточнение координат углов
        corners2 = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), criteria)
        # Фикс размерности для алгоритма fisheye (должно быть 1 x N x 2)
        imgpoints.append(corners2.reshape(1, -1, 2))
        print(f"✅ Успешно распознано: {fname}")
    else:
        print(f"❌ Не удалось найти сетку на: {fname}")

print(f"\nИтог: Из {len(images)} картинок успешно обработано: {successfully_parsed}")

if successfully_parsed == 0:
    print("❌ Ошибка: Ни одна картинка не подошла для калибровки. Расчет отменен.")
    exit()

# === 2. МАТЕМАТИЧЕСКИЙ РАСЧЕТ FISHEYE ===
print("\nЗапуск математического расчета калибровки FISHEYE...")

# Выделяем пустые массивы под матрицу камеры (K) и коэффициенты дисторсии (D)
K = np.zeros((3, 3))
D = np.zeros((4, 1))
rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(successfully_parsed)]
tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(successfully_parsed)]

# Передаем 0 вместо флагов — OpenCV применит стандартный стабильный алгоритм
rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
    objpoints,
    imgpoints,
    gray_shape,
    K,
    D,
    rvecs,
    tvecs,
    flags=0,
    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
)

print("\n=== РЕЗУЛЬТАТЫ КАЛИБРОВКИ FISHEYE ===")
print("Среднеквадратичная ошибка (RMS):", rms)
print("\nМатрица камеры K:\n", K)
print("\nКоэффициенты дисторсии D (k1, k2, k3, k4):\n", D.ravel())

# Сохраняем в файл параметры
np.savez('camera_params_fisheye.npz', mtx=K, dist=D)
print("\nПараметры Fisheye успешно сохранены в 'camera_params_fisheye.npz'")
