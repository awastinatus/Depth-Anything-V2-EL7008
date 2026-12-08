# TASKS2 — Parte 2: desarrollo propio

## Contexto
- Código base: `Depth-Anything-V2/metric_depth/`. No se modifica, todo lo nuevo o adaptado va en `agustin_depth_anything_v2/`. Los archivos que se usan son:
- `train.py`: entrenamiento. Está hecho para varias GPU (`torch.distributed`) y solo entrena con Hypersim o VKITTI.
- `dataset/kitti.py`: clase `KITTI`, solo implementa el modo validación.
- `dataset/vkitti2.py`: referencia del modo entrenamiento (redimensiona y recorta al azar a 518×518).
- `depth_anything_v2/dpt.py`: modelo métrico, el head termina en Sigmoid y la salida se multiplica por `max_depth`, así que predice metros entre 0 y `max_depth`.
- `util/loss.py` (`SiLogLoss`) y `util/metric.py` (`eval_depth`).
- Profundidad métrica = profundidad en metros (en la Parte 1 era relativa). Se usa `max_depth = 80` es el valor del modelo oficial de exterior (`--max-depth 80` en el README de `metric_depth`) y el tope estándar para evaluar en KITTI, cuyo ground truth llega hasta 80 m.
- Conjunto de validación disjunto: las 1000 imágenes de `datasets/kitti/depth_selection/val_selection_cropped/`. Vienen de 13 drives del split de validación de KITTI depth, el entrenamiento usa solo drives de `train/` de `data_depth_annotated`, así que no se mezclan. También traen intrínsecos (`intrinsics/`) y LiDAR (`velodyne_raw/`).
- Nombres repetidos: `depth_anything_v2` existe en `Depth-Anything-V2/` (relativo) y en `metric_depth/` (métrico), y mi `dataset.py` choca con el paquete `metric_depth/dataset/`. Todo lo métrico se importa desde `metric_depth/`.

## Punto 1
Enunciado: "Hacer fine-tuning del modelo Small a profundidad métrica sobre un subconjunto de KITTI (por ejemplo, 2.000 a 5.000 imágenes) usando el código de metric_depth, y evaluar en un conjunto de validación disjunto."

1. ✅ Revisa qué drives trae la carpeta `train/` de `datasets/kitti/data_depth_annotated.zip` y cuántas imágenes `image_02` tiene cada uno, y recomiéndame cuáles descargar de KITTI raw data (synced+rectified) para juntar aproximadamente 5000 imágenes de escenas variadas.
2. ✅ Crea `agustin_depth_anything_v2/make_kitti_split.py`, que genere en `agustin_depth_anything_v2/splits/` los archivos de split en el formato que leen las clases de `metric_depth/dataset/` (una línea `ruta_imagen ruta_profundidad` por imagen, con rutas relativas a la raíz para que funcionen igual en Colab): `train.txt` con `n` imágenes al azar (semilla fija, entre 2000 y 5000) de los drives   descargados, y `val.txt` con las 1000 de `val_selection_cropped`.
3. ✅ Crea `agustin_depth_anything_v2/train_kitti.py`, una copia adaptada de `metric_depth/train.py`, para hacer el fine-tuning del modelo Small (vits) a profundidad métrica: parte del checkpoint relativo `Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth` con `--pretrained-from` (carga solo el encoder, el head métrico se entrena desde cero), entrena con `splits/train.txt`, valida con `splits/val.txt` y usa `max_depth = 80`. Adaptaciones: una sola GPU sin `torch.distributed`, la   clase `KITTI` con modo entrenamiento (mismo recorte aleatorio que `VKITTI2`) y un checkpoint por época en `agustin_depth_anything_v2/checkpoints/` con opción de reanudar (Colab corta las sesiones).
4. ✅ Crea `agustin_depth_anything_v2/eval_metric.py`, que reciba la ruta de un checkpoint métrico y lo evalúe en `splits/val.txt` con `eval_depth` (profundidad en metros directa, sin alinear escala ni desplazamiento). Guarda las métricas por imagen en `resultados/` y entregame el promedio de AbsRel, RMSE y δ1.

## Punto 2
Enunciado: "Implementar un módulo propio de pseudo-LiDAR: convertir el mapa de profundidad métrica en una nube de puntos usando los intrínsecos de la cámara, compararla con el LiDAR real de KITTI y usarla para estimar la distancia a los objetos frente al vehículo."

5. ✅ Crea el módulo `agustin_depth_anything_v2/pseudo_lidar.py` con `depth_to_points(depth, K)`, que convierta el mapa de profundidad métrica (del modelo de la tarea 3) en una nube de puntos 3D usando  la matriz de intrínsecos K de cada imagen (`val_selection_cropped/intrinsics/`). Se cuenta con un módulo propio: `metric_depth/depth_to_pointcloud.py` que sirve de referencia, pero no se reutiliza.
6. ✅ Agrega a `pseudo_lidar.py` la comparación con el LiDAR real: arma la nube del LiDAR a partir de `velodyne_raw` con la misma K, calcula el error 3D por punto en los píxeles que tienen LiDAR (promedio en las 1000 imágenes de validación) y grafica ambas nubes en vista de pájaro (BEV) para una imagen.
7. ✅ Agrega a `pseudo_lidar.py` una función que, dada una caja en la imagen, estime la distancia al objeto como la mediana de Z de los puntos de la nube dentro de la caja. Evalúala con las cajas de autos, personas y bicicletas de un detector preentrenado de torchvision (COCO), comparando con la mediana del LiDAR real en la misma caja (solo cajas con puntos LiDAR).