# TASKS3 — Parte 3: experimentos y análisis

## Contexto
- Todo lo nuevo va en `agustin_depth_anything_v2/`; no se modifica nada de `Depth-Anything-V2/`.
- Se reutiliza lo hecho en partes anteriores (todo en `agustin_depth_anything_v2/`):
    - `eval_metric.py` (TASKS2/Parte 2): evalúa un checkpoint métrico en `splits/val.txt` y guarda métricas por imagen en `resultados/`.
    - `make_kitti_split.py` y `train_kitti.py` (TASKS2/Parte 2): splits y fine-tuning métrico de Small.
    - `eval_relative.py` (TASKS1/Parte 1): métricas por imagen del modo relativo en NYU y KITTI.
    - `pseudo_lidar.py` (TASKS2/Parte 2): nube de puntos y distancia a objetos.
    - Modelos métricos que se comparan (los dos son Small y usan `max_depth = 80`):
    - Mi modelo: el checkpoint del fine-tuning con KITTI real (TASKS2/Parte 2), en
    `agustin_depth_anything_v2/checkpoints/`.
    - Modelo oficial de exterior: `Depth-Anything-V2/metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vits.pth`, el Small métrico que publicaron los autores, entrenado con Virtual KITTI 2 (sintético).
    - Conjunto de evaluación: el mismo de la Parte 2 (`splits/val.txt`, las 1000 imágenes de `val_selection_cropped`).
- Cada experimento responde una pregunta explícita y termina en una conclusión (enunciado, Parte A). Las tareas producen números y figuras, las conclusiones las escribo yo.

## Punto 1
Enunciado: "Analizar el error en función de la distancia (0-10 m, 10-20 m, 20-50 m, más de 50 m)."
Pregunta: ¿cómo cambia el error con la distancia y desde qué distancia deja de ser confiable la profundidad estimada?

1. ✅ Agrega a `eval_metric.py` el error por rango de distancia del ground truth (0–10, 10–20, 20–50 y más de 50 m): AbsRel, RMSE y δ1 por rango, calculados juntando los píxeles válidos de las 1000 imágenes (no como promedio por imagen, porque muchas imágenes no tienen píxeles en todos los rangos). Córrelo con mi modelo y con el oficial, y guarda en `resultados/` una tabla LaTeX y un gráfico de cada métrica por rango. Haz lo mismo con el error de distancia a objetos de `pseudo_lidar.py` (tarea 7 de TASKS2), agrupando los objetos según su distancia en el LiDAR.

## Punto 2
Enunciado: "Comparar el modelo métrico propio con el modelo métrico oficial de exterior, y estudiar el efecto del tamaño del conjunto de fine-tuning."
Preguntas: ¿el fine-tuning con KITTI real mejora al modelo oficial, entrenado solo con datos sintéticos? ¿Cuánto depende el resultado del número de imágenes de fine-tuning?

2. ✅ Evalúa el modelo oficial de exterior con `eval_metric.py` en el mismo conjunto (su checkpoint es un `state_dict` directo, el mío guarda el modelo dentro de un diccionario junto al optimizador y la época) y genera una tabla LaTeX que compare ambos modelos en AbsRel, RMSE y δ1. Agrega como referencia la fila del paper (Tabla 4b, ViT-S fine-tuneado en KITTI: AbsRel 0.053, RMSE 2.235,  δ1 0.973), indicando que se entrenó con todo KITTI y se evaluó en otro split.
3. ✅ Estudia el efecto del tamaño del conjunto de fine-tuning: genera con `make_kitti_split.py` subconjuntos anidados de, por ejemplo, n = 1000, 2500 y 5000 imágenes (los primeros n de la misma permutación, para que cada uno contenga al anterior), entrena cada uno con `train_kitti.py` con los mismos hiperparámetros y el mismo número de iteraciones (para que la diferencia venga de los datos y no de cuánto se entrenó), evalúalos con `eval_metric.py` y grafica AbsRel, RMSE y δ1 en función de n. Si el modelo de la Parte 2 coincide con uno de los n, reutilízalo.

## Punto 3
Enunciado: "Discutir casos de falla (vidrios, cielo, superficies reflectantes). Como extensión opcional, comparar con Depth Anything 3 (2025)."
Pregunta: ¿en qué tipos de escena falla el modelo y por qué?

4. ✅ Crea `agustin_depth_anything_v2/failure_cases.py`, que guarde en `resultados/casos_falla/` una  figura por imagen con la imagen RGB, el ground truth (si existe), la predicción y el mapa de error, para:
   - las 10 peores imágenes de KITTI según el AbsRel de mi modelo métrico (CSV de `eval_metric.py`) y las 10 peores de NYU según el modo relativo de Small (CSV de `eval_relative.py`)
   - imágenes que yo elija con vidrios, cielo y superficies reflectantes, de NYU, KITTI o fotos  propias en `datasets/casos_falla/`, con la predicción del Small relativo. En KITTI el cielo no  tiene ground truth, así que ahí se revisa solo la predicción.
5. ✅ (Opcional) Agrega Depth Anything 3 (https://github.com/ByteDance-Seed/Depth-Anything-3) a las figuras de la tarea 4 con `DA3METRIC-LARGE` (su README explica cómo pasar la salida a metros con la focal de K) y, si alcanza el tiempo, evalúalo con el mismo protocolo de la tarea 2. Es un modelo Large, no Small: tenlo en cuenta al comparar.