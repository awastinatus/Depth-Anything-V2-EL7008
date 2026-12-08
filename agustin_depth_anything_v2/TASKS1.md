# TASKS1 — Parte 1: comprensión y reproducción

Protocolo (MiDaS, el cual esta en el paper): la salida del modelo es disparidad relativa. En cada imagen, ajusta escala y desplazamiento por mínimos cuadrados entre la predicción y 1/GT en los píxeles válidos, limita la disparidad alineada a >= 1/tope (NYU 10 m, KITTI 80 m), conviértela a profundidad y calcula AbsRel y δ1. Reporta el promedio sobre las imágenes.

Valores del paper (Tabla 2), AbsRel / δ1:
| Modelo                | NYU           | KITTI         |
|-----------------------|---------------|---------------|
| DA-V2 Small           | 0.053 / 0.973 | 0.078 / 0.936 |
| DA-V2 Base            | 0.049 / 0.976 | 0.078 / 0.939 |
| MiDaS v3.1 BEiT-L-512 | 0.048 / 0.980 | 0.127 / 0.850 |

1. ✅ Crea `agustin_depth_anything_v2/model.py` y mueve ahí `MODEL_CONFIGS`, `DEVICE` y la carga del checkpoint que hoy están en `developer_plot_depth.py`, como una función `load_model(encoder)`.actualiza `developer_plot_depth.py` y `developer_shapes.py` para que importen desde `model.py`, sin cambiar su comportamiento.

2. ✅ Crea `agustin_depth_anything_v2/eval_relative.py`, que evalúe DA-V2 Small y Base en modo relativo sobre un subconjunto de `n` imágenes al azar (semilla fija) de NYU y de KITTI, usando `dataset.py`, `model.py` y el protocolo de arriba. Guarda las métricas por imagen en `resultados/` e imprime el promedio de AbsRel y δ1 por modelo y dataset.

3. ✅ Agrega MiDaS v3.1 (`Intel/dpt-beit-large-512` con `transformers`) a `model.py` y a la misma evaluación, y genera una tabla LaTeX que compare los tres modelos con los valores del paper.