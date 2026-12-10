"""
TP3 - Procesamiento de Imagenes I - Deteccion de carril
=======================================================

Pipeline aplicado a cada frame (basado en la Unidad 3 - Segmentacion y en las
ayudas de la consigna):

    1. Conversion a escala de grises.
    2. Suavizado Gaussiano (cv2.GaussianBlur) para reducir ruido antes de Canny.
    3. Deteccion de bordes de Canny (cv2.Canny).
    4. Mascara poligonal (ROI) con cv2.fillPoly  -> AYUDA #2.
    5. Deteccion de segmentos con la Transformada de Hough probabilistica
       (cv2.HoughLinesP)                         -> AYUDA #1.
    6. Clasificacion de los segmentos en linea izquierda / derecha segun su
       pendiente y posicion, y ajuste de una unica recta por lado.
    7. Dibujo de las dos lineas del carril en color AZUL y grabacion del video.

Uso:
    python Deteccion_de_carril.py                 # muestra etapas + reproduce videos
    python Deteccion_de_carril.py --sin-ventanas  # solo procesa y guarda los videos
"""
import os
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt

DIR_BASE = os.path.dirname(os.path.abspath(__file__))
DIR_VIDEOS = os.path.join(DIR_BASE, "Videos")
DIR_SALIDA = os.path.join(DIR_BASE, "Resultados")
VIDEOS = ["ruta_1.mp4", "ruta_2.mp4"]

# ----------------------------------------------------------------------------
# Parametros
# ----------------------------------------------------------------------------
K_GAUSS = (5, 5)            # Kernel del filtro Gaussiano
SIGMA_GAUSS = 1.5
CANNY_TH = (50, 150)        # Umbral bajo / alto de Canny (umbralado doble)

# ROI trapezoidal, en proporciones del ancho (W) y alto (H) del frame
ROI_Y_SUP = 0.61            # altura (proporcion de H) del borde superior de la ROI
ROI_X_INF = (0.06, 0.96)    # x de los vertices inferiores (izq, der)
ROI_X_SUP = (0.45, 0.55)    # x de los vertices superiores (izq, der)

# Hough probabilistico
HOUGH_RHO = 1               # resolucion en rho [pixeles]
HOUGH_THETA = np.pi / 180   # resolucion en theta [rad]
HOUGH_TH = 20               # minimo de votos en el acumulador
HOUGH_MIN_LEN = 15          # longitud minima de segmento [pixeles]
HOUGH_MAX_GAP = 60          # distancia maxima entre puntos de una misma linea

# Filtrado de segmentos
PEND_MIN = 0.45             # |pendiente| minima (descarta segmentos casi horizontales)
PEND_MAX = 2.5              # |pendiente| maxima (descarta segmentos casi verticales)

# Suavizado temporal: promedio entre la recta del frame actual y la anterior
ALPHA = 0.3                 # peso de la recta actual

COLOR_CARRIL = (255, 0, 0)  # AZUL en BGR
GROSOR = 10


# ----------------------------------------------------------------------------
# Funciones auxiliares
# ----------------------------------------------------------------------------
def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if new_fig:
        plt.show(block=blocking)


def vertices_roi(H, W):
    """Vertices del trapecio que delimita la zona donde se espera el carril."""
    return np.array([[
        (int(ROI_X_INF[0] * W), H - 1),
        (int(ROI_X_SUP[0] * W), int(ROI_Y_SUP * H)),
        (int(ROI_X_SUP[1] * W), int(ROI_Y_SUP * H)),
        (int(ROI_X_INF[1] * W), H - 1),
    ]], dtype=np.int32)


def mascara_roi(H, W):
    """AYUDA #2: mascara poligonal creada con cv2.fillPoly."""
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, vertices_roi(H, W), 255)
    return mask


def detectar_bordes(frame):
    """Escala de grises -> suavizado Gaussiano -> Canny."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, K_GAUSS, SIGMA_GAUSS)
    bordes = cv2.Canny(blur, *CANNY_TH)
    return gray, blur, bordes


def detectar_segmentos(bordes_roi):
    """AYUDA #1: Transformada de Hough probabilistica."""
    lineas = cv2.HoughLinesP(bordes_roi, HOUGH_RHO, HOUGH_THETA, HOUGH_TH,
                             np.array([]), minLineLength=HOUGH_MIN_LEN,
                             maxLineGap=HOUGH_MAX_GAP)
    if lineas is None:
        return np.empty((0, 4), dtype=np.int32)
    return lineas.reshape(-1, 4)


def clasificar_segmentos(segmentos, W):
    """
    Separa los segmentos en izquierda / derecha.
    En coordenadas de imagen (y crece hacia abajo):
        - linea izquierda del carril -> pendiente negativa y a la izquierda del centro
        - linea derecha del carril   -> pendiente positiva y a la derecha del centro
    Se descartan segmentos casi horizontales (p.ej. juntas del asfalto) o verticales.
    """
    izq, der = [], []
    xc = W / 2
    for x1, y1, x2, y2 in segmentos:
        if x2 == x1:
            continue
        m = (y2 - y1) / (x2 - x1)
        if not (PEND_MIN <= abs(m) <= PEND_MAX):
            continue
        if m < 0 and max(x1, x2) < xc:
            izq.append((x1, y1, x2, y2))
        elif m > 0 and min(x1, x2) > xc:
            der.append((x1, y1, x2, y2))
    return izq, der


def ajustar_recta(segmentos):
    """
    Ajusta una unica recta x = a*y + b (por minimos cuadrados) a todos los
    extremos de los segmentos de un lado, ponderando por la longitud de cada
    segmento. Se parametriza x en funcion de y porque las lineas del carril
    son "mas verticales que horizontales".
    """
    if len(segmentos) == 0:
        return None
    ys, xs, ws = [], [], []
    for x1, y1, x2, y2 in segmentos:
        largo = np.hypot(x2 - x1, y2 - y1)
        ys += [y1, y2]
        xs += [x1, x2]
        ws += [largo, largo]
    a, b = np.polyfit(ys, xs, 1, w=np.sqrt(ws))
    return np.array([a, b])


def suavizar(actual, anterior):
    """Promedio exponencial entre frames para evitar saltos (y cubrir frames sin deteccion)."""
    if actual is None:
        return anterior
    if anterior is None:
        return actual
    return ALPHA * actual + (1 - ALPHA) * anterior


def puntos_recta(recta, y_inf, y_sup):
    a, b = recta
    return (int(a * y_inf + b), int(y_inf)), (int(a * y_sup + b), int(y_sup))


def dibujar_carril(frame, recta_izq, recta_der):
    """Dibuja las lineas del carril en azul (desde el borde inferior hasta el borde superior de la ROI)."""
    H, W = frame.shape[:2]
    y_inf, y_sup = H - 1, int(ROI_Y_SUP * H)
    capa = np.zeros_like(frame)
    for recta in (recta_izq, recta_der):
        if recta is not None:
            p1, p2 = puntos_recta(recta, y_inf, y_sup)
            cv2.line(capa, p1, p2, COLOR_CARRIL, GROSOR)
    salida = cv2.addWeighted(frame, 1.0, capa, 1.0, 0)
    # Se fuerza el azul puro sobre los pixeles de la linea
    salida[capa[:, :, 0] > 0] = COLOR_CARRIL
    return salida


def procesar_frame(frame, mask, estado):
    """Procesa un frame completo. 'estado' guarda las rectas del frame anterior."""
    gray, blur, bordes = detectar_bordes(frame)
    bordes_roi = cv2.bitwise_and(bordes, mask)
    segmentos = detectar_segmentos(bordes_roi)
    izq, der = clasificar_segmentos(segmentos, frame.shape[1])
    r_izq = ajustar_recta(izq)
    r_der = ajustar_recta(der)
    estado["izq"] = suavizar(r_izq, estado["izq"])
    estado["der"] = suavizar(r_der, estado["der"])
    salida = dibujar_carril(frame, estado["izq"], estado["der"])
    etapas = dict(gray=gray, blur=blur, bordes=bordes, bordes_roi=bordes_roi,
                  segmentos=segmentos, izq=izq, der=der,
                  det_izq=r_izq is not None, det_der=r_der is not None)
    return salida, etapas


# ----------------------------------------------------------------------------
# Visualizacion de las etapas del procesamiento (sobre un frame del video)
# ----------------------------------------------------------------------------
def mostrar_etapas(frame, nombre):
    H, W = frame.shape[:2]
    mask = mascara_roi(H, W)
    estado = {"izq": None, "der": None}
    salida, et = procesar_frame(frame, mask, estado)

    # ROI dibujada sobre el frame
    frame_roi = frame.copy()
    cv2.polylines(frame_roi, vertices_roi(H, W), True, (0, 255, 0), 3)

    # Todos los segmentos de Hough (rojo) y los clasificados (izq: amarillo, der: magenta)
    img_hough = frame.copy()
    for x1, y1, x2, y2 in et["segmentos"]:
        cv2.line(img_hough, (x1, y1), (x2, y2), (0, 0, 255), 2)
    img_clasif = frame.copy()
    for x1, y1, x2, y2 in et["izq"]:
        cv2.line(img_clasif, (x1, y1), (x2, y2), (0, 255, 255), 3)
    for x1, y1, x2, y2 in et["der"]:
        cv2.line(img_clasif, (x1, y1), (x2, y2), (255, 0, 255), 3)

    print(f"  Segmentos detectados por HoughLinesP: {len(et['segmentos'])}")
    print(f"  Segmentos linea izquierda: {len(et['izq'])} | linea derecha: {len(et['der'])}")
    for lado in ("izq", "der"):
        if estado[lado] is not None:
            p1, p2 = puntos_recta(estado[lado], H - 1, int(ROI_Y_SUP * H))
            print(f"  Recta {lado}: x = {estado[lado][0]:.3f}*y + {estado[lado][1]:.1f}  ->  {p1} - {p2}")

    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(16, 9))
    plt.suptitle(f"Etapas del procesamiento - {nombre}")
    ax = plt.subplot(3, 3, 1); imshow(rgb(frame), new_fig=False, title="1. Frame original", color_img=True)
    plt.subplot(3, 3, 2, sharex=ax, sharey=ax); imshow(et["gray"], new_fig=False, title="2. Escala de grises")
    plt.subplot(3, 3, 3, sharex=ax, sharey=ax); imshow(et["blur"], new_fig=False, title="3. Suavizado Gaussiano")
    plt.subplot(3, 3, 4, sharex=ax, sharey=ax); imshow(et["bordes"], new_fig=False, title="4. Bordes (Canny)")
    plt.subplot(3, 3, 5, sharex=ax, sharey=ax); imshow(rgb(frame_roi), new_fig=False, title="5. ROI poligonal (fillPoly)", color_img=True)
    plt.subplot(3, 3, 6, sharex=ax, sharey=ax); imshow(et["bordes_roi"], new_fig=False, title="6. Bordes dentro de la ROI")
    plt.subplot(3, 3, 7, sharex=ax, sharey=ax); imshow(rgb(img_hough), new_fig=False, title="7. Segmentos HoughLinesP", color_img=True)
    plt.subplot(3, 3, 8, sharex=ax, sharey=ax); imshow(rgb(img_clasif), new_fig=False, title="8. Clasificacion izq (amarillo) / der (magenta)", color_img=True)
    plt.subplot(3, 3, 9, sharex=ax, sharey=ax); imshow(rgb(salida), new_fig=False, title="9. Resultado: carril en azul", color_img=True)
    plt.tight_layout()
    plt.show(block=True)


# ----------------------------------------------------------------------------
# Procesamiento completo de un video (puntos A y B)
# ----------------------------------------------------------------------------
def crear_video_writer(ruta_out, fps, size):
    """
    Se intenta grabar en H.264 ('avc1'), que es el codec que reproducen Windows
    (Fotos / Peliculas y TV), los navegadores y VS Code. En Windows se usa el
    backend Media Foundation (cv2.CAP_MSMF), que trae el encoder H.264 del sistema.
    Si no esta disponible, se usa 'mp4v' (MPEG-4 Part 2), que solo abren
    reproductores como VLC.
    """
    if os.name == "nt":
        out = cv2.VideoWriter(ruta_out, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*'avc1'), fps, size)
        if out.isOpened():
            print("  Codec de salida: H.264 (avc1)")
            return out
    print("  Codec de salida: MPEG-4 Part 2 (mp4v) -> abrir con VLC")
    return cv2.VideoWriter(ruta_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)


def procesar_video(ruta_in, ruta_out, mostrar=True):
    cap = cv2.VideoCapture(ruta_in)
    if not cap.isOpened():
        print(f"  [ERROR] No se pudo abrir {ruta_in}")
        return
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Resolucion: {width}x{height} | FPS: {fps} | Frames: {n_frames}")

    out = crear_video_writer(ruta_out, fps, (width, height))
    mask = mascara_roi(height, width)
    estado = {"izq": None, "der": None}
    n, n_izq, n_der, n_ambas = 0, 0, 0, 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        salida, et = procesar_frame(frame, mask, estado)
        n += 1
        n_izq += et["det_izq"]
        n_der += et["det_der"]
        n_ambas += et["det_izq"] and et["det_der"]

        out.write(salida)  # el frame tiene el mismo tamano que se definio al crear 'out'

        if mostrar:
            cv2.putText(salida, f"Frame {n}/{n_frames}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 255, 255), 2)
            vista = np.hstack([
                cv2.resize(salida, (width // 2, height // 2)),
                cv2.resize(cv2.cvtColor(et["bordes_roi"], cv2.COLOR_GRAY2BGR), (width // 2, height // 2)),
            ])
            cv2.imshow("Deteccion de carril (izq) | Bordes en ROI (der) - 'q' para salir", vista)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    if mostrar:
        cv2.destroyAllWindows()

    print(f"  Frames procesados: {n}")
    print(f"  Linea izquierda detectada en {n_izq}/{n} frames ({100 * n_izq / max(n, 1):.1f}%)")
    print(f"  Linea derecha   detectada en {n_der}/{n} frames ({100 * n_der / max(n, 1):.1f}%)")
    print(f"  Ambas lineas    detectadas en {n_ambas}/{n} frames ({100 * n_ambas / max(n, 1):.1f}%)")
    print("  (en los frames sin deteccion se mantiene la recta del frame anterior)")
    print(f"  [B] Video guardado en: {ruta_out}")


def main():
    parser = argparse.ArgumentParser(description="TP3 PDI - Deteccion de carril")
    parser.add_argument("--sin-ventanas", action="store_true",
                        help="No muestra figuras ni reproduce los videos (solo procesa y guarda).")
    args = parser.parse_args()
    mostrar = not args.sin_ventanas

    os.makedirs(DIR_SALIDA, exist_ok=True)
    for nombre in VIDEOS:
        ruta_in = os.path.join(DIR_VIDEOS, nombre)
        ruta_out = os.path.join(DIR_SALIDA, nombre.replace(".mp4", "_carril.mp4"))
        print(f"\n==================== {nombre} ====================")

        # --- A. Etapas del procesamiento sobre un frame representativo ---
        cap = cv2.VideoCapture(ruta_in)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 50)
        ret, frame = cap.read()
        cap.release()
        if ret:
            print("[A] Etapas del procesamiento sobre el frame 50:")
            if mostrar:
                mostrar_etapas(frame, nombre)
            else:
                _informar_frame(frame)

        # --- A + B. Deteccion en todo el video y grabacion ---
        print("[A/B] Procesando video completo...")
        procesar_video(ruta_in, ruta_out, mostrar)


def _informar_frame(frame):
    """Version sin ventanas de mostrar_etapas: solo imprime la informacion del frame."""
    H, W = frame.shape[:2]
    estado = {"izq": None, "der": None}
    _, et = procesar_frame(frame, mascara_roi(H, W), estado)
    print(f"  Segmentos detectados por HoughLinesP: {len(et['segmentos'])}")
    print(f"  Segmentos linea izquierda: {len(et['izq'])} | linea derecha: {len(et['der'])}")


if __name__ == "__main__":
    main()
