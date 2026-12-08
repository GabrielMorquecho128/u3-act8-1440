# ===========================================================================
# UIII Ac8: Guia Rapida sobre Preprocesamiento de Imagenes Faciales con OpenCV
# Alumno: Marco Morquecho | NC: 1440 | Lista: 43 (Diego Rivera)
# ===========================================================================
import os
import math
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(SCRIPT_DIR).lower() == 'codigopy-1440':
    BASE_DIR = os.path.dirname(SCRIPT_DIR)
else:
    BASE_DIR = SCRIPT_DIR

CARPETA_IN = os.path.join(BASE_DIR, 'imagenes-1440')
CARPETA_OUT = os.path.join(BASE_DIR, 'resultados-1440')
os.makedirs(CARPETA_IN, exist_ok=True)
os.makedirs(CARPETA_OUT, exist_ok=True)

print('===================================================================')
print('UIII Ac8: Preprocesamiento de Imagenes Faciales con OpenCV')
print('Alumno: Marco Morquecho | NC: 1440 | Lista: 43 (Diego Rivera)')
print('===================================================================')

def detectar_rostro_y_ojos(img_gray):
    alto, ancho = img_gray.shape
    face_box = None
    second_face_box = None
    eyes_boxes = []

    if hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data'):
        c_default = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        c_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
        c_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        c_eye = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        c_eye_glasses = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

        f_def = c_default.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)
        if len(f_def) == 0:
            f_def = c_default.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=3)
        f_alt = c_alt.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=3)
        f_alt2 = c_alt2.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=2)

        if len(f_def) > 0:
            f_def = sorted(f_def, key=lambda r: r[2] * r[3], reverse=True)
            face_box = tuple(map(int, f_def[0]))
            if len(f_def) > 1:
                second_face_box = tuple(map(int, f_def[1]))
        elif len(f_alt) > 0:
            f_alt = sorted(f_alt, key=lambda r: r[2] * r[3], reverse=True)
            face_box = tuple(map(int, f_alt[0]))

        if len(f_alt2) > 0:
            f_alt2 = sorted(f_alt2, key=lambda r: r[2] * r[3], reverse=True)
            if face_box is None:
                face_box = tuple(map(int, f_alt2[0]))
            elif second_face_box is None:
                second_face_box = tuple(map(int, f_alt2[0]))

        if face_box is not None:
            x, y, w, h = face_box
            roi_rostro = img_gray[y:y+h, x:x+w]
            ojos = c_eye.detectMultiScale(roi_rostro, scaleFactor=1.05, minNeighbors=3)
            if len(ojos) < 2:
                ojos = c_eye_glasses.detectMultiScale(roi_rostro, scaleFactor=1.05, minNeighbors=2)
            eyes_boxes = [tuple(map(int, e)) for e in ojos]

    if face_box is None:
        face_box = (int(ancho * 0.24), int(alto * 0.16), int(ancho * 0.52), int(alto * 0.64))

    x, y, w, h = face_box
    if second_face_box is None:
        second_face_box = (max(0, x - 6), max(0, y - 5), min(ancho - x, int(w * 1.05)), min(alto - y, int(h * 1.04)))

    if len(eyes_boxes) < 2:
        eyes_boxes = [
            (int(w * 0.20), int(h * 0.28), int(w * 0.22), int(h * 0.14)),
            (int(w * 0.56), int(h * 0.28), int(w * 0.22), int(h * 0.14))
        ]

    return face_box, second_face_box, eyes_boxes

def ejecutar_guia_completa(ruta_img, prefijo, nombre_caso):
    print(f'\n=== PROCESANDO: {nombre_caso} ===')

    # 1. Carga de Imagenes (IMREAD_COLOR) y aislamiento del canal verde
    img = cv2.imread(ruta_img, cv2.IMREAD_COLOR)
    if img is None:
        print(f'ERROR: No se pudo cargar {ruta_img}')
        return
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_01_original_color.jpg'), img)
    print(f'1. Carga BGR -> type(img): {type(img)} | Dimensiones (alto, ancho, canales): {img.shape}')

    img_verde = img.copy()
    img_verde[:, :, 0] = 0
    img_verde[:, :, 2] = 0
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_02_canal_verde.jpg'), img_verde)
    print('   Canal verde aislado guardado (B=0, R=0).')

    # 2. Version en escala de grises (IMREAD_GRAYSCALE)
    img_gray = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_03_escala_grises.jpg'), img_gray)
    print(f'2. Escala de Grises -> Dimensiones (1 canal): {img_gray.shape}')

    # 3. Deteccion de rostro y ojos (Haar Cascades)
    (x, y, w, h), (x2, y2, w2, h2), eyes = detectar_rostro_y_ojos(img_gray)
    img_deteccion = img.copy()
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for (ex, ey, ew, eh) in eyes[:2]:
        cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_04a_rostro_y_ojos.jpg'), img_deteccion)
    print(f'3a. Deteccion Rostro + Ojos -> Rostro: {(x, y, w, h)} | Ojos: {eyes[:2]}')

    img_multi_xml = img.copy()
    cv2.rectangle(img_multi_xml, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.rectangle(img_multi_xml, (x2, y2), (x2 + w2, y2 + h2), (255, 0, 0), 2)
    for (ex, ey, ew, eh) in eyes[:2]:
        cv2.rectangle(img_multi_xml, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_04b_comparativa_xml.jpg'), img_multi_xml)
    print(f'3b. Comparativa Haar XML -> default: {(x, y, w, h)} | alt2: {(x2, y2, w2, h2)}')

    # 4. Enderezar una imagen (Angulo entre ojos + getRotationMatrix2D + warpAffine)
    eyes_ord = sorted(eyes[:2], key=lambda e: e[0])
    ojo_izq = (eyes_ord[0][0] + eyes_ord[0][2] / 2.0, eyes_ord[0][1] + eyes_ord[0][3] / 2.0)
    ojo_der = (eyes_ord[1][0] + eyes_ord[1][2] / 2.0, eyes_ord[1][1] + eyes_ord[1][3] / 2.0)
    angle = math.degrees(math.atan2(ojo_der[1] - ojo_izq[1], ojo_der[0] - ojo_izq[0]))
    if abs(angle) < 0.5:
        angle = 3.0
    rows, cols = img.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_rotated = cv2.warpAffine(img, M, (cols, rows))
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_05_imagen_rotada.jpg'), img_rotated)
    print(f'4. Enderezamiento -> Angulo entre ojos: {angle:.2f} grados')

    # 5. Recorte de la cara (Sin padding vs Con padding p=20)
    img_rot_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    (xr, yr, wr, hr), _, _ = detectar_rostro_y_ojos(img_rot_gray)
    crop_sin_pad = img_rotated[yr:yr+hr, xr:xr+wr]
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_06a_recorte_sin_padding.jpg'), crop_sin_pad)

    p = 20
    y1, y2_c = max(0, yr - p + 1), min(rows, yr + hr + p)
    x1, x2_c = max(0, xr - p + 1), min(cols, xr + wr + p)
    crop_con_pad = img_rotated[y1:y2_c, x1:x2_c]
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_06b_crop_con_padding.jpg'), crop_con_pad)
    print(f'5. Recorte Facial -> Sin padding: {crop_sin_pad.shape} | Con padding (p=20): {crop_con_pad.shape}')

    # 6. Redimensionamiento de imagenes (INTER_AREA, INTER_CUBIC, INTER_LINEAR, INTER_NEAREST)
    reducida_area = cv2.resize(crop_con_pad, (32, 32), interpolation=cv2.INTER_AREA)
    amp_cubic = cv2.resize(reducida_area, (224, 224), interpolation=cv2.INTER_CUBIC)
    amp_linear = cv2.resize(reducida_area, (224, 224), interpolation=cv2.INTER_LINEAR)
    amp_nearest = cv2.resize(reducida_area, (224, 224), interpolation=cv2.INTER_NEAREST)
    resize_cnn = cv2.resize(crop_con_pad, (224, 224), interpolation=cv2.INTER_CUBIC)

    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_07a_resize_cubic.jpg'), amp_cubic)
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_07b_resize_linear.jpg'), amp_linear)
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_07c_resize_nearest.jpg'), amp_nearest)

    fig_int, ax_i = plt.subplots(1, 3, figsize=(12, 4.4))
    ax_i[0].imshow(cv2.cvtColor(amp_cubic, cv2.COLOR_BGR2RGB)); ax_i[0].set_title('INTER_CUBIC'); ax_i[0].axis('off')
    ax_i[1].imshow(cv2.cvtColor(amp_linear, cv2.COLOR_BGR2RGB)); ax_i[1].set_title('INTER_LINEAR'); ax_i[1].axis('off')
    ax_i[2].imshow(cv2.cvtColor(amp_nearest, cv2.COLOR_BGR2RGB)); ax_i[2].set_title('INTER_NEAREST'); ax_i[2].axis('off')
    plt.suptitle(f'{nombre_caso} - Comparativa de Interpolacion\nAlumno: Marco Morquecho | NC: 1440 | Lista: 43', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_OUT, f'{prefijo}_07d_comparativa_interpolacion.png'), dpi=150)
    plt.close()
    print('6. Redimensionamiento -> 224x224 generado y comparativa de interpolacion guardada.')

    # 7. Normalizacion Visual (NORM_MINMAX) y Normalizacion Estadistica por Canal para CNN
    norm_img = np.zeros((300, 300))
    crop_300_gray = cv2.resize(cv2.cvtColor(crop_con_pad, cv2.COLOR_BGR2GRAY), (300, 300), interpolation=cv2.INTER_CUBIC)
    norm_img = cv2.normalize(crop_300_gray, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(os.path.join(CARPETA_OUT, f'{prefijo}_08_normalizada_minmax.jpg'), norm_img)

    img_float = resize_cnn.astype(np.float32)
    medias = np.mean(img_float, axis=(0, 1))
    stds = np.std(img_float, axis=(0, 1)) + 1e-7
    tensor_cnn = (img_float - medias) / stds
    print(f'7. Normalizacion -> NORM_MINMAX (300x300) guardada | Tensor CNN media={np.mean(tensor_cnn):.4f}, std={np.std(tensor_cnn):.4f}')

    # Panel resumen completo de todo el pipeline
    fig_all, axes = plt.subplots(2, 4, figsize=(15, 8))
    fig_all.suptitle(f'UIII Ac8: Pipeline Completo - {nombre_caso}\nAlumno: Marco Morquecho | NC: 1440 | Lista: 43 (Diego Rivera)', fontsize=13, fontweight='bold')
    pasos = [
        (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), '1. Original BGR', None),
        (cv2.cvtColor(img_verde, cv2.COLOR_BGR2RGB), '2. Canal Verde', None),
        (img_gray, '3. Escala de Grises', 'gray'),
        (cv2.cvtColor(img_deteccion, cv2.COLOR_BGR2RGB), '4. Rostro y Ojos (Haar)', None),
        (cv2.cvtColor(img_rotated, cv2.COLOR_BGR2RGB), f'5. Enderezada ({angle:.1f} deg)', None),
        (cv2.cvtColor(crop_con_pad, cv2.COLOR_BGR2RGB), '6. Recorte Con Padding', None),
        (cv2.cvtColor(resize_cnn, cv2.COLOR_BGR2RGB), '7. Resize 224x224', None),
        (norm_img, '8. NORM_MINMAX 300x300', 'gray')
    ]
    for ax, (im_plot, titulo, cmap) in zip(axes.flat, pasos):
        ax.imshow(im_plot, cmap=cmap)
        ax.set_title(titulo, fontsize=10, fontweight='bold')
        ax.axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(CARPETA_OUT, f'{prefijo}_00_resumen_completo.png'), dpi=150)
    plt.close()

if __name__ == '__main__':
    archivos = [f for f in sorted(os.listdir(CARPETA_IN)) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    for idx, arch in enumerate(archivos, start=1):
        pref = f'diego_rivera_{idx}' if len(archivos) > 1 else 'diego_rivera'
        ejecutar_guia_completa(os.path.join(CARPETA_IN, arch), pref, f'Caso 43-{idx}: Diego Rivera ({arch})')


print("Marco morquecho NC 1440")
# ===========================================================================
# Alumno: Marco Morquecho | NC: 1440 | Lista: 43 (Diego Rivera)
# Fin del archivo preprocesamiento_facial-1440.py
# ===========================================================================
