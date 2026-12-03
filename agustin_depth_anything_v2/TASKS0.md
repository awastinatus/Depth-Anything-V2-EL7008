# TASKS0 — Configuración, carga de datos y exploración del modelo

1. ✅ Crea `agustin_depth_anything_v2/dataset.py` con `load_nyu(idx)` y `load_kitti(idx)`, que retornen
   `(image, depth_gt, valid_mask)`:
   - NYU: split de test (654 imágenes) de `nyu_depth_v2_labeled.mat`, con los índices de `testNdxs`
     de `splits.mat` (índices de MATLAB, parten en 1). GT: campo `rawDepths`, en metros.
     Válido: 1e-3 < profundidad <= 10. Lee una muestra a la vez desde el `.mat`; no cargues los
     arreglos completos en memoria.
   - KITTI: las 1000 imágenes de `val_selection_cropped`, emparejando cada imagen con su GT por nombre
     de archivo. Formato del GT: ver el readme del devkit en `datasets/kitti/devkit/`.
     Válido: 1e-3 < profundidad <= 80.
   - `image`: uint8 HxWx3, en el orden de canales que espera `infer_image` (revísalo en `dpt.py`).
2. ✅ Crea `agustin_depth_anything_v2/developer_plot_depth.py` con una función
   `main_depth(dataset, encoder='vits')` que elija una imagen al azar de `dataset` ('nyu' o 'kitti'), corra DepthAnythingV2 con `infer_image` (checkpoint en `Depth-Anything-V2/checkpoints/`) y grafique lado a lado la imagen RGB, la profundidad GT (con los píxeles inválidos enmascarados) y la salida del modelo, cada una con su barra de color. Imprime shape, dtype y mín/máx de los tres arreglos.
3. ✅ Usando @Depth-Anything-V2/depth_anything_v2/dpt.py y @Depth-Anything-V2/depth_anything_v2/dinov2.py, explica la entrada y salida de cada estructura relevante: preprocesamiento (`image2tensor`),  encoder DINOv2 (`get_intermediate_layers`: qué capas usa vits y por qué varias), head DPT
   (proyecciones, capas de resize, bloques de fusión, head de salida) y la interpolación final en `infer_image`. Da las dimensiones en cada paso como [batch, canales, H, W] o [batch, tokens, hidden], para vits y una imagen de NYU (480x640). Esta tarea es sin código.
4. ✅ Crea `agustin_depth_anything_v2/developer_shapes.py`, que registre forward hooks en esos módulos e imprima los shapes reales para una imagen de NYU, para verificar la tarea 3.