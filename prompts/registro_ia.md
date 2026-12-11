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

## <03-12-2026> · TASKS3 #5 · da3_predict.py y failure_cases.py
- **Prompt:** "ahora sigue con la tarea 5 de @agustin_depth_anything_v2/TASKS3.md".
- **Resultado:** DA3METRIC-LARGE corre en un entorno uv aparte (`agustin_depth_anything_v2/da3_env/`), porque DA3 exige numpy < 2. `da3_predict.py` pasa la salida a metros como dice el README de DA3 (focal · salida / 300, con la focal de K escalada a la resolución procesada), evalúa las 1000 imágenes de validación de KITTI con el mismo protocolo de la tarea 2 y guarda las predicciones de las 40 imágenes de las figuras. `failure_cases.py` las agrega como columna extra (en las fotos propias, sin K, se muestra 1 / salida). AbsRel / RMSE / δ1: propio 0.094 / 3.411 / 0.910, DA3METRIC-LARGE 0.114 / 3.933 / 0.873, oficial 0.132 / 5.261 / 0.806. DA3 es Large y no vio KITTI, y aun así queda entre los dos Small.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna de mi parte. Claude agregó `addict` al entorno de DA3 (DA3 lo usa sin declararlo) y pasa las imágenes de a una, porque varias imágenes en una llamada se tratan como vistas de la misma escena.
- **Archivos modificados:** `agustin_depth_anything_v2/failure_cases.py`.
- **Archivos nuevos:** `agustin_depth_anything_v2/da3_predict.py`, `agustin_depth_anything_v2/resultados/metric_da3metric_large.csv`, `agustin_depth_anything_v2/resultados/da3_comparison.tex` y `agustin_depth_anything_v2/resultados/da3/` (40 `.npy`). Código de DA3 en `Depth-Anything-3/` y entorno en `agustin_depth_anything_v2/da3_env/` (ambos en `.gitignore`).

## <06-12-2026> · TASKS4 #1 · demo/demo.py
- **Prompt:** "Necesito que leas el contexto completo de TASKS4 y luego haz la tarea 1 de @agustin_depth_anything_v2/TASKS4.md"
- **Resultado:** `demo.py` lee video de la webcam (índice) o del celular (URL de DroidCam), estima la profundidad métrica de cada cuadro con `--model interior` (Hypersim, 20 m) o `--model propio` (mi KITTI, 80 m) y muestra lado a lado el video y el mapa de profundidad, con los FPS y el rango en metros. En CPU a 1280×720: `--input-size` 252 da 5.7 FPS y 518 da 0.9 FPS.
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna en el código. El índice 0 era la cámara virtual de DroidCam (pantalla verde) y la webcam del PC es el 1; para el celular se usa la URL `http://<ip>:4747/video`. 
- **Archivos modificados:** `pyproject.toml` y `uv.lock` (se agregó `open3d` con `uv add`).
- **Archivos nuevos:** `agustin_depth_anything_v2/demo/demo.py`.

## <06-12-2026> · TASKS4 #2 · demo/demo.py
- **Prompt:** "ahora haz la tarea 2 de @agustin_depth_anything_v2/TASKS4.md"
- **Resultado:** Se dibuja una caja con el mouse y se muestra en vivo la distancia (mediana de Z en la caja, con `depth_to_points` y `box_distance` de `pseudo_lidar.py`). La tecla `s` guarda el cuadro limpio, la vista completa (`_vista.png`) y una fila en `resultados/demo/mediciones.csv`.
- **Correcciones (hechas por mí o pedidas a Claude):** Pedí que se guardara también la imagen con la caja y el mapa de calor (antes solo se guardaba el cuadro limpio), así se agregó `_vista.png`. Claude pasó las coordenadas de la caja a enteros de Python porque `cv2.rectangle` no acepta enteros de numpy.
- **Archivos modificados:** `agustin_depth_anything_v2/demo/demo.py`.
- **Archivos nuevos:** capturas y `mediciones.csv` en `agustin_depth_anything_v2/resultados/demo/`.

## <06-12-2026> · TASKS4 #3 · demo/calibrate_camera.py
- **Prompt:** "entonces ahora haz la tarea 3 de @agustin_depth_anything_v2/TASKS4.md"
- **Resultado:** `calibrate_camera.py` muestra la cámara, marca el tablero cuando lo detecta y guarda una foto con `c`. Al salir calibra con todas las fotos (`findChessboardCorners`, `cornerSubPix` y `calibrateCamera`) y escribe K en `demo/camera/K_<nombre>.txt` (9 números, como KITTI). K no depende del tamaño de los cuadrados, por eso el tablero se define en unidades de cuadro. Webcam del PC (640×480): 83 fotos, error de reproyección (RMS) 0.321 px, fx 650.8. Celular (1280×720, 10-12-2026): 37 fotos, RMS 0.345 px, fx 850.7.
- **Correcciones (hechas por mí o pedidas a Claude):** Imprimí un tablero de 10×7 cuadros (9×6 esquinas). Borré las fotos malas (tablero curvo o borroso), que subían el RMS a 1.1–1.8 px y sesgaban fx ~5%. Al borrar fotos, el nombre de la siguiente se repetía y sobrescribía una existente, Claude lo cambió a "número más alto + 1".
- **Archivos modificados:** ninguno.
- **Archivos nuevos:** `agustin_depth_anything_v2/demo/calibrate_camera.py`, `agustin_depth_anything_v2/demo/camera/K_webcam_pc.txt`, `agustin_depth_anything_v2/demo/camera/K_celular.txt` y las fotos de calibración en `demo/camera/fotos_webcam_pc/` y `demo/camera/fotos_celular/`.

## <06-12-2026> · TASKS4 #4 · demo/demo.py
- **Prompt:** "ahora haz la tarea 4 de @agustin_depth_anything_v2/TASKS4.md"
- **Resultado:** Con `p` se congela el cuadro y se abre su nube de puntos en open3d (`depth_to_points` con la K de `--camera`), coloreada con el mismo cuadro y girada (Y y Z invertidos) para verla derecha. Al cerrar la ventana el video sigue. En la vista lateral se ven las capas de profundidad de la escena y los *flying pixels* (estelas en los bordes de los objetos).
- **Correcciones (hechas por mí o pedidas a Claude):** Ninguna en el código. Guardé capturas de la nube con la tecla `P` de open3d en `resultados/demo/nube/`.
- **Archivos modificados:** `agustin_depth_anything_v2/demo/demo.py` (K se lee de `demo/camera/K_<--camera>.txt`).
- **Archivos nuevos:** `agustin_depth_anything_v2/resultados/demo/nube/` (capturas de open3d).

## <06-12-2026> · Validación con huincha · demo/validate_distances.py
- **Prompt:** "arma un script con los resultados de las mediciones"
- **Resultado:** Medí con huincha 10 objetos entre 0.5 y 2.8 m con el celular y con la webcam (con y sin luz). `validate_distances.py` vuelve a pasar cada captura por el modelo interior a 252, 364 y 518, con la misma caja y K, y compara con la huincha (reproduce exacto los 49 valores de la demo). Webcam a 518: AbsRel 0.25 en total y 0.09–0.10 para objetos a ≥ 1.5 m. Celular a 518: 0.51 y 0.23. A 252 los errores llegan a 1.0–1.55. La luz no influye. Los objetos cercanos (≤ 1.15 m) se sobrestiman con todas las configuraciones.
- **Correcciones (hechas por mí o pedidas a Claude):** Con el celular a 252 las distancias salían 2–4 veces mayores. Claude sugirió que quizás medí mal, yo insistí en que las medidas estaban bien y propuse probar con la webcam con un alargador USB, lo que mostró que la cámara importa: la webcam (~52° de campo de visión, más cercano a Hypersim) se equivoca menos que el celular (~74°). Claude movió la etiqueta del eje x del gráfico porque se superponía.
- **Archivos modificados:** ninguno.
- **Archivos nuevos:** `agustin_depth_anything_v2/demo/validate_distances.py` y en `agustin_depth_anything_v2/resultados/demo/`: `distancias_reales.csv` (mis medidas con huincha), `validacion_distancias.csv`, `validacion_distancias.tex` y `validacion_distancias.png`.

## <10-12-2026> · TASKS4 #5 · demo/demo_colab.ipynb
- **Prompt:** "ahora haz la tarea 5 de TASKS4"
- **Resultado:** Notebook de Colab (plan B, GPU T4) que clona mi repo privado con el token guardado en los Secrets de Colab (`GITHUB_TOKEN`), descarga el checkpoint de Hypersim de Hugging Face y lee mi `latest.pth` desde Google Drive si `MODEL = 'propio'`. Captura la webcam del navegador con JavaScript (`getUserMedia` a 640×480 y un `grabFrame()` que devuelve cada cuadro como JPEG), muestra en vivo el video y la profundidad lado a lado a 518 con los FPS, mide la distancia en una caja dada por coordenadas (con una grilla cada 50 px para leerlas en el cuadro congelado) y dibuja la nube de puntos 3D con plotly (1 de cada 3 píxeles por eje, 34 000 puntos). Reutiliza `depth_to_points` y `box_distance` de `pseudo_lidar.py`. Lo probé en Colab y funciona.
- **Correcciones (hechas por mí o pedidas a Claude):** Elegí Google Drive para mi checkpoint (no es público) y Claude cambió la ruta a mi carpeta de Drive. Antes de probarlo en Colab, Claude lo probó localmente simulando la cámara con una captura guardada (2.432 m contra 2.428 m de `demo.py`, por la compresión JPEG).
- **Archivos modificados:** `agustin_depth_anything_v2/TASKS4.md` (tarea 5 marcada).
- **Archivos nuevos:** `agustin_depth_anything_v2/demo/demo_colab.ipynb`.
