# PDI_TP3_Grupo14

Trabajo Práctico N° 3 — Procesamiento de Imágenes I

## Contenido

| Archivo | Descripción |
|---|---|
| `Deteccion_de_carril.py` | Script principal — Detección automática de las líneas del carril y generación de los videos de salida. |
| `Informe_TP3_Grupo14.pdf` | Informe con la descripción del algoritmo, los resultados y las conclusiones. |
| `Videos/` | Videos de entrada (`ruta_1.mp4` y `ruta_2.mp4`). |
| `Resultados/` | Videos de salida generados (`ruta_1_carril.mp4` y `ruta_2_carril.mp4`). |

## Requisitos

- **Python** 3.13.2

| Librería | Versión |
|---|---|
| opencv-python | 5.1.0.95 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |

### Instalación

```bash
pip install opencv-python==5.1.0.95 numpy==2.5.5 matplotlib==3.11.2
```

## Ejecución

> **Importante:** el script busca los videos de entrada en la carpeta `Videos/` del repositorio,
> por lo que deben mantenerse en esa ubicación.

### Detección de carril

```bash
python Deteccion_de_carril.py
```

Al ejecutarse, para cada video (`ruta_1.mp4` y `ruta_2.mp4`) el script:

1. Muestra una figura de Matplotlib con las 9 etapas del procesamiento sobre el frame 50 e informa los segmentos y rectas detectadas por consola (cerrar la ventana para continuar).
2. Procesa y reproduce el video en tiempo real junto a los bordes detectados dentro de la ROI. Se puede interrumpir con la tecla `q`, aunque para grabar el video completo se debe dejar finalizar la reproducción.
3. Guarda el video resultante con el carril resaltado en azul en la carpeta `Resultados/` e informa por consola el porcentaje de frames detectados.
