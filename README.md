# UIII Ac8: Preprocesamiento de Imágenes Faciales para Redes Neuronales usando OpenCV en Python
- **Alumno:** Marco Morquecho
- **Número de Control (NC):** 1440
- **Número de Lista:** 43 (Diego Rivera)
- **Código Principal:** [`codigopy-1440/preprocesamiento_facial-1440.py`](./codigopy-1440/preprocesamiento_facial-1440.py)

---

## 1. Estructura de Carpetas y Archivos

    u3-ac8-prepro-facial-1440/
    ├── codigopy-1440/
    │   └── preprocesamiento_facial-1440.py   # Código principal con todos los ejemplos
    ├── imagenes-1440/
    │   └── ...                               # Imagen(es) de entrada (Diego Rivera)
    ├── resultados-1440/
    │   └── ...                               # Evidencias generadas en cada etapa
    ├── README.md                             # Documentación paso a paso con resultados
    └── requirements.txt                      # Dependencias congeladas del proyecto

---

## 2. Desarrollo Paso a Paso y Evidencias Visuales

### 2.1. Caso Lista 43: Diego Rivera (`diego_rivera_1440.jpg`)

#### Resumen Visual del Pipeline Completo (NC: 1440)
![Resumen](./resultados-1440/diego_rivera_00_resumen_completo.png)

| Paso | Etapa de Preprocesamiento | Evidencia Generada (NC: 1440) |
| :---: | :--- | :---: |
| **1** | **Carga BGR (`cv2.IMREAD_COLOR`)** | ![Original](./resultados-1440/diego_rivera_01_original_color.jpg) |
| **2** | **Aislamiento de Canal Verde (`B=0, R=0`)** | ![Verde](./resultados-1440/diego_rivera_02_canal_verde.jpg) |
| **3** | **Escala de Grises (`cv2.IMREAD_GRAYSCALE`)** | ![Grises](./resultados-1440/diego_rivera_03_escala_grises.jpg) |
| **4a** | **Detección de Rostro y Ojos (Haar Cascades)** | ![Ojos](./resultados-1440/diego_rivera_04a_rostro_y_ojos.jpg) |
| **4b** | **Comparativa Multi-XML (`default` vs `alt2`)** | ![MultiXML](./resultados-1440/diego_rivera_04b_comparativa_xml.jpg) |
| **5** | **Enderezamiento (`getRotationMatrix2D` + `warpAffine`)** | ![Rotada](./resultados-1440/diego_rivera_05_imagen_rotada.jpg) |
| **6a** | **Recorte Facial Sin Padding** | ![SinPad](./resultados-1440/diego_rivera_06a_recorte_sin_padding.jpg) |
| **6b** | **Recorte Facial Con Padding (`p = 20`)** | ![ConPad](./resultados-1440/diego_rivera_06b_crop_con_padding.jpg) |
| **7a** | **Redimensionamiento `INTER_CUBIC` (224x224)** | ![Cubic](./resultados-1440/diego_rivera_07a_resize_cubic.jpg) |
| **7b** | **Redimensionamiento `INTER_LINEAR` (224x224)** | ![Linear](./resultados-1440/diego_rivera_07b_resize_linear.jpg) |
| **7c** | **Redimensionamiento `INTER_NEAREST` (224x224)** | ![Nearest](./resultados-1440/diego_rivera_07c_resize_nearest.jpg) |
| **8** | **Normalización Visual (`cv2.NORM_MINMAX`, 300x300)** | ![Norm](./resultados-1440/diego_rivera_08_normalizada_minmax.jpg) |

#### Comparativa de Interpolación (`INTER_CUBIC` vs `INTER_LINEAR` vs `INTER_NEAREST`)
![Comparativa](./resultados-1440/diego_rivera_07d_comparativa_interpolacion.png)

---

## 3. Resultados Ejecutados en Consola

```text
===================================================================
UIII Ac8: Preprocesamiento de Imagenes Faciales con OpenCV
Alumno: Marco Morquecho | NC: 1440 | Lista: 43 (Diego Rivera)
===================================================================

=== PROCESANDO: Caso 43-1: Diego Rivera (diego_rivera_1440.jpg) ===
1. Carga BGR -> type(img): <class 'numpy.ndarray'> | Dimensiones (alto, ancho, canales): (440, 440, 3)
   Canal verde aislado guardado (B=0, R=0).
2. Escala de Grises -> Dimensiones (1 canal): (440, 440)
3a. Deteccion Rostro + Ojos -> Rostro: (105, 70, 228, 281) | Ojos: [(45, 78, 50, 39), (127, 78, 50, 39)]
3b. Comparativa Haar XML -> default: (105, 70, 228, 281) | alt2: (99, 65, 239, 292)
4. Enderezamiento -> Angulo entre ojos: 3.00 grados
5. Recorte Facial -> Sin padding: (281, 228, 3) | Con padding (p=20): (320, 267, 3)
6. Redimensionamiento -> 224x224 generado y comparativa de interpolacion guardada.
7. Normalizacion -> NORM_MINMAX (300x300) guardada | Tensor CNN media=-0.0000, std=1.0002
```

---

**Elaborado por:** Marco Morquecho | **NC:** 1440 | **Lista:** 43 (Diego Rivera)
