import os
import cv2
import numpy as np

# === 1. НАСТРОЙКИ ПУТЕЙ ===
PARAMS_FILE = 'camera_params_fisheye.npz'
INPUT_IMAGE = 'calibration_images/calib_1783625662.jpg'  # Имя вашего снимка

if not os.path.exists(PARAMS_FILE) or not os.path.exists(INPUT_IMAGE):
    print("❌ Ошибка: Убедитесь, что camera_params_fisheye.npz и field_snapshot.jpg лежат в папке!")
    exit()

# === 2. ВЫПРЯМЛЕНИЕ СНИМКА (FISHEYE) ===
print("Загрузка параметров и выпрямление кадра...")
with np.load(PARAMS_FILE) as data:
    mtx, dist = data['mtx'], data['dist']

img = cv2.imread(INPUT_IMAGE)
h, w = img.shape[:2]

# Подготовка выпрямленной картинки (balance=0.0 для обрезки черных краев)
new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(mtx, dist, (w, h), np.eye(3), balance=0.0)
mapx, mapy = cv2.fisheye.initUndistortRectifyMap(mtx, dist, np.eye(3), new_K, (w, h), cv2.CV_32FC1)
undistorted_img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)

# === 3. ИНТЕРАКТИВНЫЙ ВЫБОР ТОЧЕК ===
clicked_points = []
display_img = undistorted_img.copy()

def mouse_callback(event, x, y, flags, param):
    global clicked_points, display_img
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < 4:
            clicked_points.append([x, y])
            # Рисуем точку и её порядковый номер
            cv2.circle(display_img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(display_img, str(len(clicked_points)), (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Mark 4 Points", display_img)
            print(f"Точка {len(clicked_points)} зафиксирована: Пиксели ({x}, {y})")
            
            if len(clicked_points) == 4:
                print("\n🎉 Все 4 точки выбраны! Закройте окно изображения (нажмите любую клавишу), чтобы продолжить.")

# Создаем окно и вешаем обработчик мыши
cv2.namedWindow("Mark 4 Points")
cv2.setMouseCallback("Mark 4 Points", mouse_callback)

print("\nИНСТРУКЦИЯ:")
print("1. Кликните поочередно по 4 опорным точкам на картинке.")
print("2. После 4-го клика нажмите ЛЮБУЮ КЛАВИШУ на клавиатуре в окне с картинкой.\n")

cv2.imshow("Mark 4 Points", display_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(clicked_points) < 4:
    print("❌ Ошибка: Вы выбрали меньше 4 точек. Перезапустите скрипт.")
    exit()

# === 4. ВВОД РЕАЛЬНЫХ КООРДИНАТ И РАСЧЕТ ===
pixel_pts = np.array(clicked_points, dtype=np.float32)
real_pts = []

print("\n--- ВВОД РЕАЛЬНЫХ КООРДИНАТ ДЛЯ ВЫБРАННЫХ ТОЧЕК ---")
print("Вводите координаты в метрах через пробел (например: 1.25 0.5)")

for i in range(4):
    while True:
        try:
            user_input = input(f"Введите Реальные X и Y для Точки {i+1} (в метрах): ")
            x_m, y_m = map(float, user_input.split())
            real_pts.append([x_m, y_m])
            break
        except ValueError:
            print("⚠️ Неверный формат! Введите два числа через пробел, например: 0.0 1.5")

real_pts = np.array(real_pts, dtype=np.float32)

# Считаем матрицу гомографии H
H, _ = cv2.findHomography(pixel_pts, real_pts)

# Сохраняем готовую матрицу в файл
np.save('homography_matrix.npy', H)

print("\n=== УСПЕХ ===")
print("Матрица гомографии H успешно рассчитана:")
print(H)
print("\nМатрица сохранена в файл 'homography_matrix.npy'")
print("Теперь вы можете использовать её для мгновенного перевода пикселей в метры!")
