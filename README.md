# Depth Anything V2: reproducción y extensión a profundidad métrica

Proyecto final de **EL7008 Procesamiento Avanzado de Imágenes** (Universidad de Chile). Reproduce y extiende
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Yang et al., NeurIPS 2024) para estimación
de profundidad monocular.

| Parte | Qué se hizo |
|---|---|
| **1. Reproducción** | Evaluación de los modelos relativos Small (vits) y Base (vitb) en NYU Depth v2 y KITTI, comparados con MiDaS v3.1 y con la Tabla 2 del paper. |
| **2. Desarrollo propio** | Fine-tuning de Small a profundidad métrica con un subconjunto de KITTI y módulo pseudo-LiDAR (profundidad → nube de puntos → distancia a objetos), comparado con el LiDAR real. |
| **3. Análisis** | Error según la distancia, comparación con el modelo métrico oficial de exterior y con Depth Anything 3, efecto del tamaño del conjunto de entrenamiento y casos de falla. |
| **Demo** | Profundidad métrica en vivo desde una webcam o un celular, distancia a un objeto seleccionado y nube de puntos 3D (local en CPU/GPU o en Colab). |

## Estructura del repositorio

```
depth_anything_v2_macro/
├── Depth-Anything-V2/            código original, sin modificar
│   ├── checkpoints/              checkpoints relativos (no incluidos, ver Instalación)
│   └── metric_depth/checkpoints/ checkpoints métricos oficiales (no incluidos)
├── agustin_depth_anything_v2/    código propio
│   ├── TASKS0.md … TASKS4.md     enunciado de cada tarea, en el orden en que se hicieron
│   ├── *.py                      scripts de evaluación, entrenamiento y análisis (ver Reproducción)
│   ├── splits/                   splits de KITTI (train_n1000/2500/4988.txt y val.txt)
│   ├── demo/                     demostración en vivo, calibración de cámara y notebook de Colab
│   ├── da3_env/                  entorno uv separado para Depth Anything 3
│   └── resultados/               todas las tablas (.tex), figuras (.png) y métricas por imagen (.csv)
├── prompts/                      registro de uso de IA y versiones del CLAUDE.md
├── datasets/                     NYU y KITTI (no incluidos, ver Instalación)
└── pyproject.toml, uv.lock       entorno del proyecto (uv)
```

Los archivos con prefijo `developer_` son scripts de prueba y visualización, no forman parte del pipeline.

## Procedencia del código

| Ruta | Origen |
|---|---|
| `Depth-Anything-V2/` | Repositorio oficial, commit [`a561b849`](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf), guardado tal cual en el commit `2da8d41`. **Sin modificaciones** (`git diff 2da8d41 HEAD -- Depth-Anything-V2` está vacío). |
| `agustin_depth_anything_v2/train_kitti.py` | Copia adaptada de `Depth-Anything-V2/metric_depth/train.py`: una sola GPU sin `torch.distributed`, clase `KITTI` con modo entrenamiento, checkpoint por época con `--resume`. |
| Resto de `agustin_depth_anything_v2/` | Código propio. Reutiliza el modelo, `SiLogLoss` y `eval_depth` de `Depth-Anything-V2/` importándolos, sin copiarlos. |
| MiDaS v3.1 BEiT-L-512 | `Intel/dpt-beit-large-512` de Hugging Face, cargado con `transformers` (`model.py`). |
| `Depth-Anything-3/` (no incluido) | [Repositorio oficial de DA3](https://github.com/ByteDance-Seed/Depth-Anything-3), commit `3d835ec1`, usado solo en `da3_predict.py`. |

El código propio se escribió con asistencia de Claude Code; cada tarea está documentada en
[`prompts/registro_ia.md`](prompts/registro_ia.md).

## Instalación

Requiere [uv](https://docs.astral.sh/uv/). Desde la raíz del repositorio:

```bash
uv sync    # crea .venv con Python 3.11 y PyTorch (wheels CUDA 13.0; también funciona en CPU)
```

Para mover el entorno a otro equipo, el proyecto no debe estar dentro de una carpeta sincronizada por OneDrive
(uv no puede crear vínculos ahí).

### Checkpoints (no incluidos en git)

| Archivo | Dónde va | Descarga |
|---|---|---|
| `depth_anything_v2_vits.pth` | `Depth-Anything-V2/checkpoints/` | [Hugging Face](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth) |
| `depth_anything_v2_vitb.pth` | `Depth-Anything-V2/checkpoints/` | [Hugging Face](https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth) |
| `depth_anything_v2_metric_vkitti_vits.pth` | `Depth-Anything-V2/metric_depth/checkpoints/` | [Hugging Face](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth) |
| `depth_anything_v2_metric_hypersim_vits.pth` | `Depth-Anything-V2/metric_depth/checkpoints/` | [Hugging Face](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth) |
| `latest.pth` (modelo propio) | `agustin_depth_anything_v2/checkpoints/` | No es público: se genera con `train_kitti.py` (Parte 2). |

### Datasets (no incluidos en git)

| Dataset | Archivos | Ruta |
|---|---|---|
| [NYU Depth v2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) | `nyu_depth_v2_labeled.mat` y `splits.mat` (split oficial; se usan las 654 imágenes de `testNdxs`) | `datasets/nyu_depth_v2/` |
| [KITTI depth](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) (requiere cuenta) | `data_depth_selection.zip` → `depth_selection/val_selection_cropped/` (1000 imágenes con GT, LiDAR e intrínsecos) | `datasets/kitti/depth_selection/` |
| KITTI depth, GT de entrenamiento | `data_depth_annotated.zip` (solo `train/<drive>/proj_depth/groundtruth/image_02/` de los 13 drives de abajo) | `datasets/kitti/data_depth_annotated/train/` |
| [KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) (synced+rectified) | 13 drives: `2011_09_26` 0009, 0015, 0022, 0028, 0039, 0051, 0070, 0093; `2011_09_28` 0002, 0016, 0021, 0039; `2011_09_29` 0004 | `datasets/kitti/raw/<fecha>/<drive>_sync/` |
| Fotos propias (casos de falla) | 8 fotos sin ground truth, privadas | `datasets/casos_falla_propias/` |

Los splits de KITTI ya están en `agustin_depth_anything_v2/splits/` (rutas relativas a la raíz). El conjunto de
validación (`val_selection_cropped`) viene de drives distintos a los de entrenamiento.

### Depth Anything 3 (opcional, solo Parte 3)

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C Depth-Anything-3 checkout 3d835ec1
uv sync --project agustin_depth_anything_v2/da3_env   # entorno aparte: DA3 exige numpy < 2
```

## Reproducción

Todos los comandos se corren desde la raíz con `uv run python <script>`. Los scripts construyen sus rutas desde la
raíz del proyecto, usan semillas fijas y guardan sus salidas en `agustin_depth_anything_v2/resultados/`.

| Parte | Comando | Salida |
|---|---|---|
| 1 | `agustin_depth_anything_v2/eval_relative.py 200` | `relative_n200_seed0.csv` y `.tex` (Small, Base y MiDaS en 200 imágenes al azar de NYU y de KITTI, semilla 0) |
| 2 | `agustin_depth_anything_v2/make_kitti_split.py <n>` | `splits/train_n<n>.txt` y `splits/val.txt` |
| 2 | `agustin_depth_anything_v2/train_kitti.py --epochs 20` | `checkpoints/latest.pth` (fine-tuning métrico de vits con 4988 imágenes, ~2 h en una RTX 3080) |
| 2, 3 | `agustin_depth_anything_v2/eval_metric.py <checkpoints…>` | `metric_checkpoints_*.csv`, `metric_comparison.tex`, `metric_ranges.tex` y `.png` |
| 2, 3 | `agustin_depth_anything_v2/pseudo_lidar.py <checkpoints…>` | `pseudo_lidar_*` (error 3D vs. LiDAR, BEV, distancia a objetos detectados y por rango) |
| 3 | `agustin_depth_anything_v2/train_kitti.py --n 1000 --epochs 100 --val-every 5 --save-path agustin_depth_anything_v2/checkpoints_n1000` (y `--n 2500 --epochs 40 --val-every 2` con `checkpoints_n2500`) | Modelos con menos datos y el mismo número de iteraciones (~25 000) |
| 3 | `agustin_depth_anything_v2/size_effect.py` | `size_effect.tex` y `.png` |
| 3 | `agustin_depth_anything_v2/da3_predict.py` (en el entorno de DA3, ver abajo) | `metric_da3metric_large.csv`, `da3_comparison.tex` y `da3/*.npy` |
| 3 | `agustin_depth_anything_v2/failure_cases.py` | `casos_falla/` (40 figuras: peores de NYU y KITTI, elegidas con vidrios, cielo o reflejos y fotos propias) |
| Demo | `agustin_depth_anything_v2/demo/validate_distances.py` | `demo/validacion_distancias.*` (distancia estimada vs. huincha) |

`<checkpoints…>` es una o más rutas, por ejemplo `agustin_depth_anything_v2/checkpoints/latest.pth
Depth-Anything-V2/metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vits.pth`.

DA3 corre en su propio entorno:

```bash
DA3_LOG_LEVEL=WARN uv run --project agustin_depth_anything_v2/da3_env python agustin_depth_anything_v2/da3_predict.py
```

## Resultados principales

**Parte 1: profundidad relativa** (escala y desplazamiento alineados por mínimos cuadrados en disparidad; entre
paréntesis, el valor del paper). Tabla: [`relative_n200_seed0.tex`](agustin_depth_anything_v2/resultados/relative_n200_seed0.tex).

| Modelo | NYU AbsRel ↓ | NYU δ1 ↑ | KITTI AbsRel ↓ | KITTI δ1 ↑ |
|---|---|---|---|---|
| DA-V2 Small | 0.054 (0.053) | 0.969 (0.973) | 0.080 (0.078) | 0.940 (0.936) |
| DA-V2 Base | 0.049 (0.049) | 0.972 (0.976) | 0.079 (0.078) | 0.942 (0.939) |
| MiDaS v3.1 BEiT-L-512 | 0.047 (0.048) | 0.979 (0.980) | 0.113 (0.127) | 0.876 (0.850) |

**Parte 2: profundidad métrica en KITTI** (1000 imágenes de validación, metros directos, sin alinear). Tablas:
[`metric_comparison.tex`](agustin_depth_anything_v2/resultados/metric_comparison.tex) y, con DA3 (Parte 3),
[`da3_comparison.tex`](agustin_depth_anything_v2/resultados/da3_comparison.tex).

| Modelo | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |
|---|---|---|---|
| Propio (Small, fine-tuning con 4988 imágenes reales de KITTI) | **0.094** | **3.411** | **0.910** |
| Oficial (Small, Virtual KITTI 2) | 0.132 | 5.261 | 0.806 |
| DA3METRIC-LARGE (Large, sin KITTI) | 0.114 | 3.933 | 0.873 |

- **Pseudo-LiDAR:** error 3D medio contra el LiDAR real de 2.53 m (oficial: 3.55 m). La distancia a autos, personas
  y bicicletas detectados con Faster R-CNN tiene un error relativo mediano de 0.092 en 9565 cajas
  ([`pseudo_lidar_summary.tex`](agustin_depth_anything_v2/resultados/pseudo_lidar_summary.tex)).

**Parte 3: análisis**
- **Error según la distancia:** los dos modelos empeoran con la distancia; sobre 50 m, el propio tiene AbsRel 0.148 y
  el oficial 0.316 ([`metric_ranges.tex`](agustin_depth_anything_v2/resultados/metric_ranges.tex)).
- **Tamaño del conjunto de fine-tuning:** con 1000, 2500 y 4988 imágenes el AbsRel es 0.099, 0.098 y 0.094: más datos
  mejoran poco, y con 1000 imágenes reales ya se supera al modelo oficial
  ([`size_effect.tex`](agustin_depth_anything_v2/resultados/size_effect.tex)).
- **Casos de falla:** espejos y vidrios en NYU (el sensor mide el reflejo y el modelo predice la pared), cielo y
  superficies reflectantes en KITTI ([`casos_falla/`](agustin_depth_anything_v2/resultados/casos_falla/)).

**Demo: validación con huincha** (10 objetos entre 0.5 y 2.8 m, modelo de interior Hypersim). Con la webcam y
`--input-size 518`, el error relativo es ~0.10 para objetos a 1.5 m o más; los objetos cercanos se sobrestiman y
el celular (gran angular) se equivoca más ([`validacion_distancias.tex`](agustin_depth_anything_v2/resultados/demo/validacion_distancias.tex)).

## Demo

Usa el modelo métrico oficial de interior (`--model interior`, Hypersim, hasta 20 m) o el propio de KITTI
(`--model propio`, hasta 80 m). La distancia es Z (profundidad a lo largo del eje de la cámara), calculada con
`depth_to_points` y `box_distance` de `pseudo_lidar.py`.

1. **Calibrar la cámara** con un tablero de ajedrez impreso (9×6 esquinas internas); guarda `demo/camera/K_<nombre>.txt`:
   ```bash
   uv run python agustin_depth_anything_v2/demo/calibrate_camera.py --source 0 --name webcam_pc
   ```
   `c` guarda una foto si se detecta el tablero; `q` termina y calibra. Ya están calibradas `webcam_pc` (640×480) y
   `celular` (1280×720, vía DroidCam). K vale solo a la resolución con que se calibró.
2. **Correr la demo:**
   ```bash
   uv run python agustin_depth_anything_v2/demo/demo.py --source 0 --camera webcam_pc --input-size 518
   ```
   `--source` es el índice de la cámara o una URL (por ejemplo `http://<ip>:4747/video` de DroidCam). Arrastrar con
   el mouse dibuja una caja y muestra su distancia en vivo; `s` guarda el cuadro y la medición en
   `resultados/demo/`; `p` congela el cuadro y abre su nube de puntos 3D (open3d); `q` sale. En CPU, `--input-size`
   más bajo corre más rápido pero es menos preciso (518 es la resolución validada).
3. **Plan B en Colab** (GPU T4): [`demo/demo_colab.ipynb`](agustin_depth_anything_v2/demo/demo_colab.ipynb). Clona
   este repositorio con un token de GitHub de solo lectura guardado en los *Secrets* de Colab (`GITHUB_TOKEN`), captura
   la webcam del navegador, mide la distancia en una caja dada por coordenadas y muestra la nube 3D con plotly. Para
   `MODEL = 'propio'`, lee `latest.pth` desde Google Drive.

## Uso de IA

El registro de cada tarea (prompt, resultado, correcciones y archivos) está en
[`prompts/registro_ia.md`](prompts/registro_ia.md). Las instrucciones dadas al asistente están en
[`CLAUDE.md`](CLAUDE.md), con sus versiones anteriores en `prompts/`.
