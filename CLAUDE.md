# CLAUDE.md

Este archivo orienta a Claude Code (claude.ai/code) cuando trabaja con el código de este repositorio.

## Propósito
Proyecto final de EL7008 Procesamiento Avanzado de Imágenes (Universidad de Chile): reproducir y
extender Depth Anything V2 (Yang et al., NeurIPS 2024) para estimación de profundidad monocular.
- Parte 1: evaluar los modelos relativos Small (vits) y Base (vitb) en subconjuntos de NYU Depth v2 y
  KITTI (alineación de escala y desplazamiento por mínimos cuadrados, AbsRel y δ1) y comparar con
  MiDaS v3.1 y con la Tabla 2 del paper.
- Parte 2: hacer fine-tuning de vits a profundidad métrica en un subconjunto de KITTI con
  `metric_depth/`, evaluar en un conjunto de validación disjunto y construir un módulo pseudo-LiDAR
  (profundidad métrica → nube de puntos con los intrínsecos de la cámara, comparada con el LiDAR real
  de KITTI y usada para estimar la distancia a los objetos frente al vehículo).
- Parte 3: error en función de la distancia, comparación con el modelo métrico oficial de exterior,
  efecto del tamaño del conjunto de fine-tuning y casos de falla.
- Demostración final: profundidad en vivo desde video de webcam o celular, distancia métrica a un
  objeto seleccionado y nube de puntos 3D.
Soy estudiante y debo defender cada línea en la presentación oral: explica qué haces y por qué.

## Estructura del repositorio
- `Depth-Anything-V2/`: **código original sin modificar** (commit `a561b849`, guardado tal cual). No lo modifiques salvo que una tarea lo pida; todo cambio va a la tabla de procedencia del `README.md`.
- `agustin_depth_anything_v2/`: mi código (nuevo) y los archivos de tareas (`TASKS*.md`). Los scripts importan el modelo agregando `Depth-Anything-V2/` a `sys.path`.
- `prompts/`: mi registro de uso de IA (`registro_ia.md`) y las versiones del CLAUDE.md. No lo edites salvo que te lo pida.
- `Depth-Anything-V2/checkpoints/`: checkpoints relativos `depth_anything_v2_vits.pth` y  `depth_anything_v2_vitb.pth`. Los checkpoints métricos van en
  `Depth-Anything-V2/metric_depth/checkpoints/`. Los `*.pth` están en `.gitignore`.
- `datasets/` (en `.gitignore`):
- `nyu_depth_v2/`: `nyu_depth_v2_labeled.mat` (MATLAB v7.3 -> `h5py`) y `splits.mat` (`scipy.io`). La evaluación usa las 654 imágenes de test listadas en `testNdxs` (índices desde 1).
- `kitti/depth_selection/val_selection_cropped/`: `image/`, `groundtruth_depth/`, `velodyne_raw/`, `intrinsics/` (1000 archivos cada una). Los PNG de profundidad son uint16, metros = valor / 256, 0 = inválido. Las carpetas `test_*` no tienen ground truth.
- `kitti/devkit_depth/devkit/readme.txt`: readme del devkit oficial de KITTI (formato de profundidad).
- Se esta guardando los resultados en resultados/

## Entorno y comandos
- Local: Windows + VS Code, gestionado con **uv** en la raíz del repo (Python 3.11, PyTorch desde el
  índice de wheels CUDA 13.0 configurado en `pyproject.toml`), GPU: <modelo de GPU NVIDIA>.
  No hay tests, linters ni pasos de build.
- Ejecuciones pesadas: Google Colab, GPU T4 (15 GB). Ahí torch viene preinstalado: instala solo los
  paquetes que falten, nunca reinstales torch y no corras `uv sync`. La T4 no soporta bfloat16: usa
  float16 o float32.
- Una sola GPU: nada de entrenamiento distribuido.
- Ningún experimento debe superar ~6–8 horas de GPU; los entrenamientos largos guardan checkpoints
  para poder retomarse entre sesiones de Colab.

```bash
uv sync                                   # crea o actualiza .venv
uv add <paquete>                          # agrega una dependencia (nunca pip install en local)
uv run python <script>                    # corre cualquier script con el entorno del proyecto
```

Los scripts originales cargan los checkpoints con rutas relativas (`checkpoints/...`), así que se
corren desde dentro de `Depth-Anything-V2/` (o de `metric_depth/` para los scripts métricos):

```bash
cd Depth-Anything-V2
uv run python run.py --encoder vits --img-path assets/examples --outdir depth_vis [--pred-only] [--grayscale] [--input-size 518]
uv run python run_video.py --encoder vits --video-path assets/examples_video --outdir video_depth_vis
```

`--img-path` acepta una imagen, una carpeta (búsqueda recursiva) o una lista `.txt` de rutas.
`app.py` (demo en Gradio) y `metric_depth/depth_to_pointcloud.py` (open3d) necesitan paquetes que no
están en `pyproject.toml`.

## Arquitectura (código original)

- `depth_anything_v2/dpt.py` — `DepthAnythingV2` = encoder ViT DINOv2 (`dinov2.py`, `dinov2_layers/`) + `DPTHead`. Cuatro capas intermedias del encoder (los índices dependen del tamaño del encoder) se reensamblan en features multiescala y se fusionan (`util/blocks.py`). La configuración de cada encoder (`features`, `out_channels`) para `vits/vitb/vitl/vitg` está duplicada en el diccionario `model_configs` de cada script y debe coincidir con el checkpoint.
- `infer_image(bgr_uint8, input_size=518)` es el punto de entrada de la inferencia: BGR→RGB, redimensiona manteniendo la proporción con el lado menor ≥ `input_size` y ambos lados múltiplos de 14 (`util/transform.py`), normaliza con las medias de ImageNet, hace el forward e interpola bilinealmente de vuelta al tamaño original HxW. El dispositivo se elige automáticamente dentro de `image2tensor` (cuda → mps → cpu).
- **La salida del modelo relativo es profundidad inversa (disparidad) invariante afín**, pasada por ReLU: mayor = más cerca, con escala y desplazamiento desconocidos. Para evaluar contra ground truth métrico (NYU/KITTI) hay que alinear escala y desplazamiento en espacio de disparidad (como MiDaS) antes de calcular las métricas.
- `metric_depth/` contiene una **copia separada** de `depth_anything_v2/`; la única diferencia es que el head termina en `Sigmoid` y la salida se multiplica por `max_depth` (20 interior/Hypersim, 80 exterior/VKITTI) → profundidad en metros. No mezcles checkpoints entre las dos copias.
- `metric_depth/train.py` hace fine-tuning desde un checkpoint relativo (`--pretrained-from`) con `SiLogLoss` (`util/loss.py`); está diseñado para lanzarse con `torch.distributed` (`dist_train.sh`). Las clases de dataset (`dataset/*.py`) leen archivos de split con `ruta_imagen ruta_profundidad` separados por espacio. `util/metric.py::eval_depth` calcula las métricas estándar (d1–d3, abs_rel, sq_rel, rmse, rmse_log, log10, silog) sobre tensores ya enmascarados.

## Convenciones
- Los archivos con prefijo `developer_` son scripts de prueba y visualización, no parte del pipeline.
- Código mínimo: solo lo que pide la tarea. Sin código defensivo, sin chequeos redundantes, sin
  funciones auxiliares ni opciones que no haya pedido.
- Mis scripts construyen las rutas desde la raíz del proyecto (no desde el directorio actual); los
  scripts originales se corren desde dentro de `Depth-Anything-V2/`.
- Todo número del informe debe poder reproducirse con un script de `agustin_depth_anything_v2/`
  (semillas fijas, resultados guardados en `agustin_depth_anything_v2/results/`).
- Nunca escribas credenciales ni tokens (cuenta de KITTI, GitHub) en código o notebooks.
- Las tareas están en `agustin_depth_anything_v2/TASKS*.md`. Haz solo la tarea que te indique; cuando esté lista, márcala con un check en vez de borrarla.
- Explica en español; el código y los comentarios, en inglés.