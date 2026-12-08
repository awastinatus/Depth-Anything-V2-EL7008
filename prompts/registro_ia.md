## <17-11-2026> · TASKS0 #1 · dataset.py
- **Prompt:** "Haz la tarea 1 de @agustin_depth_anything_v2/TASKS0.md"
- **Resultado:** Funcionó a la primera. Antes de escribir el código, Claude revisó el orden de canales que espera `infer_image` (BGR), los ejes invertidos del `.mat` al leerlo con h5py y el formato del GT de KITTI en el readme del devkit (uint16, metros = valor/256, 0 = inválido). Ambos loaders entregan imagen y GT del mismo tamaño, y las 1000 imágenes de KITTI tienen GT.
- **Lo que verifiqué yo:** Leí el código línea por línea y revisé los formatos; además abrí una imagen y su GT para confirmar que calzan visualmente.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna.
- **Archivos:** nuevo `agustin_depth_anything_v2/dataset.py`.

## <17-11-2026> · TASKS0 #2 · developer_plot_depth.py
- **Prompt:** "Haz la tarea 2 de @agustin_depth_anything_v2/TASKS0.md"
- **Resultado:** Funcionó a la primera con NYU y KITTI. El script elige una imagen al azar, carga el modelo con la configuración de `run.py`, corre `infer_image` y grafica la imagen RGB, el GT con los píxeles inválidos enmascarados y la predicción. La salida del modelo es disparidad relativa, no metros.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna, acepté que la imagen RGB no lleve barra de color, porque una imagen de 3 canales no tiene una escala que representar.
- **Archivos:** nuevo `agustin_depth_anything_v2/developer_plot_depth.py`.

## <17-11-2026> · TASKS0 #3 · Output task0.3.md
- **Prompt:** "Haz la tarea 3 de @agustin_depth_anything_v2/TASKS0.md" y "escribe todo esto en el .md Output task0.3.md"
- **Resultado:** Funcionó a la primera (sin código). Claude explicó las dimensiones de cada etapa para vits y una imagen de NYU: `image2tensor` redimensiona a [1, 3, 518, 686], el encoder usa los bloques [2, 5, 8, 11] para mezclar detalle local y contexto global, el head DPT arma una pirámide multiescala y la fusiona, e `infer_image` vuelve a [480, 640]. La tarea 4 confirmó todas las dimensiones.
- **Correcciones (hechas por mí o pedidas a Claude):** Claude dijo que había marcado la tarea con ✅ sin haberlo hecho, asi que lo corregi.
- **Archivos:** nuevo `agustin_depth_anything_v2/Output task0.3.md`.

## <17-11-2026> · TASKS0 #4 · developer_shapes.py
- **Prompt:** "Haz la tarea 4 de @agustin_depth_anything_v2/TASKS0.md"
- **Resultado:** Funcionó en una sola vuelta. El script registra forward hooks en los módulos de la tarea 3 e imprime sus shapes reales para una imagen de NYU, todos coincidieron con la explicación.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna de mi parte. Claude quitó el hook sobre el modelo completo, que nunca se activaba porque `infer_image` llama a `self.forward()` directamente.
- **Archivos:** nuevo `agustin_depth_anything_v2/developer_shapes.py`.

## <25-11-2026> · TASKS1 #1 · agustin_depth_anything_v2/model.py
- **Prompt:** "Ahora sigamos con Task1.md, lee el contexto de la tarea que te deje y luego sigue con la tarea 1 de @agustin_depth_anything_v2/TASKS1.md"
- **Resultado:** Funcionó a la primera. `MODEL_CONFIGS`, `DEVICE` y la carga del checkpoint se movieron a `model.py` como `load_model(encoder)`, y los dos scripts `developer_` ahora la importan. Ambos se comportan igual que antes, y `load_model('vitb')` carga Base con 97.5 M de parámetros.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna en el código. Claude detectó que la carpeta de resultados estaba definida de forma inconsistente y decidí usar `agustin_depth_anything_v2/resultados/` y creé la carpeta.
- **Archivos:** nuevo `agustin_depth_anything_v2/model.py`; modificados `developer_plot_depth.py`, `developer_shapes.py` y `TASKS1.md`.

## <25-11-2026> · TASKS1 #2 · agustin_depth_anything_v2/eval_relative.py
- **Prompt:** "Ahora haz la tarea 2 de @agustin_depth_anything_v2/TASKS1.md"
- **Resultado:** Funcionó a la primera. El script evalúa Small y Base sobre `n` imágenes al azar con semilla fija, alineando escala y desplazamiento por mínimos cuadrados en espacio de disparidad, y guarda AbsRel y δ1 por imagen. Lo corrí con n = 200 y reproduce la Tabla 2 del paper (por ejemplo, Small NYU 0.054 / 0.969 contra 0.053 / 0.973). NYU idx 310 falla en ambos modelos: candidato a caso de falla para la Parte 3.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna en el código. Claude supuso que el borde de las imágenes de NYU empeoraba las métricas, lo comprobó y la hipótesis resultó falsa (el mal resultado era ruido de usar solo 10 imágenes). El valor de n = 200 lo elegí yo.
- **Archivos nuevos:** `agustin_depth_anything_v2/eval_relative.py` `resultados/relative_n200_seed0.csv`


## <25-11-2026> · TASKS1 #3 · agustin_depth_anything_v2/eval_relative.py
- **Prompt:** "Ahora haz la tarea 3 de @agustin_depth_anything_v2/TASKS1.md"
- **Resultado:** Se instaló transformers 5.26 con uv. MiDaS se agregó como la clase `MiDaS` en `model.py`, con el mismo `infer_image` que DA-V2, así que el loop de evaluación no cambió; por decisión mía se mantuvo la proporción de la imagen. En NYU (interior), MiDaS es levemente mejor que DA-V2 (0.047 contra 0.049–0.054) y coincide con el paper (0.048 / 0.980). En KITTI (exterior), DA-V2 es claramente mejor: MiDaS tiene un AbsRel más alto (0.113 contra 0.080) y le gana a Small en solo el 11 % de las imágenes. Small logra casi el mismo rendimiento en interiores con 14 veces menos parámetros que MiDaS (25 M contra 345 M) y gana con claridad en exteriores.
- **Correcciones (hechas por mí o pedidas a Claude):** No hubo correcciones.
- **Archivos modificados:**  `agustin_depth_anything_v2/model.py` , `agustin_depth_anything_v2/eval_relative.py`, `pyproject.toml` y `uv.lock`
- **Archivos nuevos:** `agustin_depth_anything_v2/resultados/relative_n200_seed0.tex`.

## <30-11-2026> · TASKS2 #1 · selección de drives de KITTI raw
- **Prompt:** "Descargue los zips necesarios en datasets/kitti, ahora haz la tarea 1 (del punto 1) de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:**Claude leyó el índice de `data_depth_annotated.zip` sin descomprimirlo: `train/` tiene 138 drives y 42 949 mapas de GT de `image_02`, con tamaños muy desiguales (de 12 a 5167 por drive). El zip trae solo GT, así que las fotos hay que descargarlas de KITTI raw. Claude recomendó 13 drives medianos de City, Residential, Road y Campus, todos de `train/` (los 13 drives de `val/` quedan fuera, así que la validación es disjunta), que suman 4988 pares. Después de descargarlos, Claude verificó que cada GT tiene su imagen, los 5 primeros y 5 últimos frames de cada drive no tienen GT.
- **Correcciones (hechas por mí o pedidas a Claude):** Claude dijo que eran 15 drives cuando eran 13 y lo corregí. Las categorías las dio de memoria, sin verifica, las confirmé yo en la página de KITTI.
- **Archivos modificados:** `agustin_depth_anything_v2/TASKS2.md`.
- **Archivos nuevos:** ninguno en el repo, los 13 drives quedaron en `datasets/kitti/raw/` (en `.gitignore`).

## <30-11-2026> · TASKS2 #2 · make_kitti_split.py
- **Prompt:** "ahora haz la tarea 2 de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:** Funcionó a la primera. Como las clases de `metric_depth/dataset/` leen el GT con `cv2.imread`, Claude primero extrajo del zip solo el GT de `image_02` de los 13 drives (4988 archivos, 648 MB) en `datasets/kitti/data_depth_annotated/train/`. El script parte de cada mapa de GT, le asocia su foto del raw (mismo drive y frame) y elige `n` pares al azar con semilla 0 para `train.txt` y  `val.txt` tiene las 1000 de `val_selection_cropped`. Las rutas son relativas a la raíz y usan `/`, para que funcionen en Colab. Se verificó que las 10 000 rutas existen, que GT e imagen tienen el mismo tamaño y que dos corridas dan un `train.txt` idéntico. La mitad de `val.txt` (500) son de la cámara derecha (`image_03`).
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna. Claude lo probó con n = 4000; el valor final de `n` lo decido yo.
- **Archivos modificados:** `agustin_depth_anything_v2/TASKS2.md`.
- **Archivos nuevos:** `agustin_depth_anything_v2/make_kitti_split.py`, `agustin_depth_anything_v2/splits/train.txt` y `agustin_depth_anything_v2/splits/val.txt`.

## <30-11-2026> · TASKS2 #3 · train_kitti.py
- **Prompt:** "ahora haz la tarea 3 de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:** Copia adaptada de `metric_depth/train.py` para una sola GPU sin `torch.distributed`, con clase `KITTI` con modo train (mismo redimensionado y recorte aleatorio 518×518 que `VKITTI2`), con solo el encoder del checkpoint relativo de vits (el head métrico parte de cero), `max_depth = 80`, semillas fijas y `latest.pth` guardado cada época con `--resume` para retomar. Se agregó tensorboard con uv. Claude lo probó con 1 época más 1 reanudada. Por decisión mía entrené con n = 4988 (n total) y 20 épocas en mi RTX 3080 lo cual demoro al rededor de 2 h. La pérdida de entrenamiento bajó todo el tiempo (0.128 a 0.043), pero la validación se estancó desde la época 1 (AbsRel entre 0.091 y 0.109). Época final: AbsRel 0.094, RMSE 3.41 m, δ1 0.910.
- **Correcciones (hechas por mí o pedidas a Claude):** La primera prueba falló al importar: `metric_depth/dataset/` no tiene `__init__.py` y Python usaba mi `dataset.py`, Claude lo corrigió poniendo `metric_depth/` en `sys.path[0]`. Decidí sobrescribir un solo checkpoint y evaluar la última época, no la mejor en val (val es el conjunto de prueba).
- **Archivos modificados:** `pyproject.toml` y `uv.lock`.
- **Archivos nuevos:** `agustin_depth_anything_v2/train_kitti.py`; `agustin_depth_anything_v2/checkpoints/latest.pth` y el log de TensorBoard (el `.pth` está en `.gitignore`).

## <30-11-2026> · TASKS2 #4 · eval_metric.py
- **Prompt:** "entonces ahora sigue con la tarea 4 de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:** El script recibe la ruta de un checkpoint, carga el modelo métrico vits y lo evalúa en las 1000 imágenes de `splits/val.txt` con `eval_depth`, en metros directos y sin alinear escala ni desplazamiento. Reutiliza la clase `KITTI` de `train_kitti.py` y el mismo protocolo del loop de validación. Lo corrí yo con `latest.pth` (época 19), donde se obtuvieron los siguientes resultados: AbsRel 0.094, RMSE 3.411 m, δ1 0.910, idénticos a la validación de la última época del entrenamiento. El error es parejo (mediana de AbsRel 0.091, máximo 0.201), las 3 peores imágenes son de la cámara derecha (`image_03`), candidatas a casos de falla para la Parte 3. No es comparable con la Parte 1 (0.080 en KITTI), donde se alineaban escala y desplazamiento con el GT.
- **Correcciones (hechas por mí o pedidas a Claude):** La primera corrida se quedó pegada con `ModuleNotFoundError: No module named 'train_kitti'`, esto paso porque en Windows, los procesos del DataLoader reimportan el script sin mi carpeta en `sys.path`. Claude lo había advertido y lo corrigió con `num_workers=0`.
- **Archivos nuevos:** `agustin_depth_anything_v2/eval_metric.py` y `agustin_depth_anything_v2/resultados/metric_checkpoints_latest.csv`.

## <30-11-2026> · TASKS2 #5 · pseudo_lidar.py
- **Prompt:** "ahora sigue con la tarea 5 de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:** Funcionó a la primera. `depth_to_points(depth, K)` retroproyecta cada píxel con el modelo pinhole (X = (u − cx)·Z/fx, Y = (v − cy)·Z/fy) y devuelve la nube como [H, W, 3] en el sistema de la cámara, para que cada punto siga asociado a su píxel (lo necesitan las tareas 6 y 7). A diferencia de `metric_depth/depth_to_pointcloud.py`, que supone el centro óptico en el centro de la imagen y una focal fija, usa la K real de cada imagen, que en `val_selection_cropped` ya viene ajustada al recorte (cy = 149.85, no 176). Claude lo verificó con el modelo de la tarea 3: al reproyectar con K, los puntos vuelven a su píxel (error cercano a 10⁻¹³ px), y el camino frente al auto queda 1.62 m bajo la cámara (1.66 m con el LiDAR y la altura real es 1.65 m).
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna.
- **Archivos nuevos:** `agustin_depth_anything_v2/pseudo_lidar.py`.

## <30-11-2026> · TASKS2 #6 · pseudo_lidar.py
- **Prompt:** "ahora sigue con la tarea 6 de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:** Funcionó a la primera. Se agregaron `load_val` (imagen, K y LiDAR de `velodyne_raw`), `lidar_error` (distancia 3D entre el punto del modelo y el del LiDAR en el mismo píxel, solo LiDAR ≤ 80 m) y `plot_bev` (vista de pájaro X vs Z). Como ambos puntos están en el mismo rayo de la cámara, el error 3D es el error de profundidad por el largo del rayo. En las 1000 imágenes de validación, el error 3D promedio es 2.525 m (mediana por imagen 2.41 m, máximo 5.77 m, cercano a 18.700 puntos LiDAR por imagen). En el BEV las nubes calzan hasta 25 m y más lejos el pseudo-LiDAR se dispersa en profundidad.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna de mi parte. Claude movió la leyenda del gráfico fuera de los ejes porque tapaba datos.
- **Archivos modificados:** `agustin_depth_anything_v2/pseudo_lidar.py`.
- **Archivos nuevos:** `agustin_depth_anything_v2/resultados/pseudo_lidar_error_checkpoints_latest.csv` y `agustin_depth_anything_v2/resultados/pseudo_lidar_bev_checkpoints_latest.png` (en la Parte 2 se llamaban `pseudo_lidar_error.csv` y `pseudo_lidar_bev.png`; en TASKS3 #1 se renombraron con el nombre del modelo y son el mismo archivo, idéntico byte a byte, para la Parte 2 y la Parte 3).

## <30-11-2026> · TASKS2 #7 · pseudo_lidar.py
- **Prompt:** "ahora sigue con la tarea 7 de @agustin_depth_anything_v2/TASKS2.md"
- **Resultado:** Funcionó a la primera. `box_distance(points, box)` estima la distancia como la mediana de Z de los puntos de la nube dentro de la caja (la mediana ignora el fondo mientras el objeto ocupe la mayor parte de la caja). Se evaluó con Faster R-CNN ResNet50-FPN v2 de torchvision (COCO), con las clases persona, bicicleta y auto y un puntaje ≥ 0.5, comparando con la mediana del LiDAR real en la misma caja (solo cajas con LiDAR). En 9565 cajas, el error relativo mediano es 0.092 (similar al AbsRel por píxel, 0.094) y el promedio 0.170, inflado por pocas cajas chicas o en el borde donde los puntos LiDAR caen en el fondo. Por clase (mediana): bicicleta 0.065, auto 0.088, persona 0.167 (objetos delgados, la caja tiene mucho fondo). Con ≥ 50 puntos LiDAR por caja, el error baja (mediana 0.078).
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna. Claude agregó después el error relativo mediano al resumen impreso, porque el promedio está dominado por outliers.
- **Archivos modificados:** `agustin_depth_anything_v2/pseudo_lidar.py`.
- **Archivos nuevos:** `agustin_depth_anything_v2/resultados/pseudo_lidar_boxes_checkpoints_latest.csv` (en la Parte 2 se llamaba `pseudo_lidar_boxes.csv`; en TASKS3 #1 se renombró con el nombre del modelo y es el mismo archivo, idéntico byte a byte, para la Parte 2 y la Parte 3).

## <08-12-2026> · TASKS3 #1 · eval_metric.py y pseudo_lidar.py
- **Prompt:** "Ahora quiero que leas el contexto de TASKS3 para empezar con el punto 1, especificamente la tarea 1 de @agustin_depth_anything_v2/TASKS3.md"
- **Resultado:** Funcionó a la primera. Los dos scripts ahora aceptan varios checkpoints (el mío, con los pesos en `['model']`, y el oficial, un `state_dict` directo). Como el checkpoint oficial no estaba en el proyecto, Claude lo descargó de Hugging Face. `eval_metric.py` calcula AbsRel, RMSE y δ1 por rango del GT (0–10, 10–20, 20–50 y >50 m) juntando los píxeles de las 1000 imágenes, por otro lado `pseudo_lidar.py` agrupa los objetos según su distancia en el LiDAR. Ambos guardan una tabla LaTeX y un gráfico. Por píxel, los dos modelos empeoran con la distancia y el mío es mejor en todos los rangos, con más diferencia lejos (>50 m: AbsRel 0.148 vs 0.316 y δ1 0.755 vs 0.316). En objetos, los dos están parejos hasta 50 m y sobre 50 m el oficial duplica el error (6.6 vs 11.5 m). Mis resultados de la Parte 2 se reprodujeron exactos.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna. Para evaluar dos modelos en una corrida, los archivos de `pseudo_lidar.py` pasaron a llevar el nombre del modelo, a petición mía, Claude borró los archivos viejos de la Parte 2 (idénticos a los nuevos) y actualizó las entradas TASKS2 #6 y #7.
- **Archivos modificados:** `agustin_depth_anything_v2/eval_metric.py`y `agustin_depth_anything_v2/pseudo_lidar.py`
- **Archivos nuevos:** en `agustin_depth_anything_v2/resultados/`: `metric_ranges.tex`, `metric_ranges.png`, `pseudo_lidar_ranges.tex`, `pseudo_lidar_ranges.png` y los CSV/BEV del modelo oficial (`*_checkpoints_depth_anything_v2_metric_vkitti_vits.*`). Checkpoint oficial en `Depth-Anything-V2/metric_depth/checkpoints/` (en `.gitignore`).

## <02-12-2026> · TASKS3 #2 · eval_metric.py
- **Prompt:** "ahora sigue con la tarea 2 (del punto 2) de @agustin_depth_anything_v2/TASKS3.md"
- **Resultado:** Funcionó a la primera. `eval_metric.py` ahora genera una tabla LaTeX con el promedio por imagen de AbsRel, RMSE y δ1 de cada modelo, más la fila del paper (Tabla 4b) con una nota de que se entrenó con todo KITTI y se evaluó en otro split. Mi modelo supera al oficial en las tres métricas: AbsRel 0.094 vs 0.132, RMSE 3.411 vs 5.261 m, δ1 0.910 vs 0.806. El paper (0.053 / 2.235 / 0.973) queda mejor, pero no es comparable directo (todo KITTI, otro split y más entrenamiento). Los números por rango de la tarea 1 se reprodujeron exactos.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna.
- **Archivos modificados:** `agustin_depth_anything_v2/eval_metric.py`.
- **Archivos nuevos:** `agustin_depth_anything_v2/resultados/metric_comparison.tex`.

## <03-12-2026> · TASKS3 #3 · make_kitti_split.py, train_kitti.py y size_effect.py
- **Prompt:** "ahora sigue con la tarea 3 (punto 2) de @agustin_depth_anything_v2/TASKS3.md"
- **Resultado:** `make_kitti_split.py` genera subconjuntos anidados (los primeros n de una misma permutación con semilla 0): `train_n1000.txt`, `train_n2500.txt` y `train_n4988.txt`, con el mismo `val.txt`. Se entrenaron n = 1000 (100 épocas) y n = 2500 (40 épocas) con el mismo número de iteraciones que el modelo de la Parte 2 (~25 000), para que solo cambie la cantidad de datos. `size_effect.py` evalúa los tres modelos y el oficial en las 1000 imágenes de validación. AbsRel / RMSE / δ1: n = 1000 -> 0.099 / 3.454 / 0.900, n = 2500 -> 0.098 / 3.457 / 0.904, n = 4988 -> 0.094 / 3.411 / 0.910, oficial -> 0.132 / 5.261 / 0.806. Más datos mejoran poco, y hasta con 1000 imágenes reales se supera al oficial. Con n = 1000 el mejor valor durante el entrenamiento (AbsRel 0.095) fue mejor que el final, con un indicio de sobreajuste. La tabla usa siempre el último checkpoint.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna de mi parte. Claude corrió los entrenamientos y la evaluación. Para ahorrar tiempo agregó a `train_kitti.py` las opciones `--n` y `--val-every`, guardó el checkpoint antes de validar y usó `persistent_workers=True`: en Windows los workers del DataLoader se recreaban en cada época y costaban unos 25 s. Se borró `splits/train.txt` porque era idéntico a `train_n4988.txt`.
- **Archivos modificados:** `agustin_depth_anything_v2/make_kitti_split.py` y `agustin_depth_anything_v2/train_kitti.py`.
- **Archivos nuevos:** `agustin_depth_anything_v2/size_effect.py`, `agustin_depth_anything_v2/splits/train_n{1000,2500,4988}.txt`, `agustin_depth_anything_v2/resultados/size_effect.tex`, `agustin_depth_anything_v2/resultados/size_effect.png` y `agustin_depth_anything_v2/resultados/metric_checkpoints_n{1000,2500}_latest.csv`. Checkpoints en `agustin_depth_anything_v2/checkpoints_n1000/` y `agustin_depth_anything_v2/checkpoints_n2500/` (los `.pth` están en `.gitignore`), con logs en `agustin_depth_anything_v2/checkpoints_n{1000,2500}.log`.

## <03-12-2026> · TASKS3 #4 · failure_cases.py
- **Prompt:** "ahora sigue con la tarea 4 (punto 3) de @agustin_depth_anything_v2/TASKS3.md"
- **Resultado:** `failure_cases.py` guarda en `resultados/casos_falla/` una figura por imagen con RGB, GT, predicción y error |pred − GT| / GT por píxel (AbsRel de la imagen en el título) donde se tiene las 10 peores de KITTI con mi modelo métrico, las 10 peores de NYU con el Small relativo (alineado al GT como en la Parte 1), 6 elegidas de NYU y 6 de KITTI con vidrios, cielo o reflejos (Small relativo alineado) y 8 fotos propias de `datasets/casos_falla_propias/` (solo disparidad relativa, sin GT). Los AbsRel de los títulos coinciden con los CSV de `eval_metric.py` y `eval_relative.py`. Para usar el modelo relativo y el métrico en el mismo script, el métrico se importa como `metric_depth.depth_anything_v2.dpt` y así no choca con la copia relativa. En NYU, 3 de las 10 peores tienen espejo (310, 306, 26): el Kinect mide el reflejo y el modelo predice la pared.
- **Correcciones (hechas por mí o pedidas a Claude):** Yo elegí las imágenes de KITTI (29, 37, 289, 328, 442 y 787) con una hoja de miniaturas que Claude generó (`developer_kitti_thumbnails.py`). Claude propuso las de NYU según las etiquetas de espejo y ventana (310, 299, 26, 3, 138), pedí una sexta distinta, y Claude descartó un televisor (#84, AbsRel 0.024, no muestra falla) y eligió la #136 (mamparas de vidrio, AbsRel 0.113). La ruta de las fotos propias se cambió a `datasets/casos_falla_propias/`, el nombre de mi carpeta.
- **Archivos modificados:** `agustin_depth_anything_v2/eval_relative.py` (la alineación de escala y desplazamiento pasó a una función `align`, el resultado es el mismo).
- **Archivos nuevos:** `agustin_depth_anything_v2/failure_cases.py`, `agustin_depth_anything_v2/developer_kitti_thumbnails.py`, `agustin_depth_anything_v2/resultados/casos_falla/` (40 figuras) y `agustin_depth_anything_v2/resultados/miniaturas_kitti/` (10 hojas de miniaturas). Fotos propias en `datasets/casos_falla_propias/` (en `.gitignore`).
