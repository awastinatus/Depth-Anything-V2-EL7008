# TASKS0 #3 — Entradas y salidas de Depth Anything V2 (vits, imagen de NYU 480×640)

Supuestos: **vits**, una imagen de **NYU de 480×640** e `input_size=518` (el valor por defecto). Para
vits, `embed_dim=384`, `features=64` y `out_channels=[48, 96, 192, 384]`.

Fuentes: [dpt.py](../Depth-Anything-V2/depth_anything_v2/dpt.py),
[dinov2.py](../Depth-Anything-V2/depth_anything_v2/dinov2.py),
[util/transform.py](../Depth-Anything-V2/depth_anything_v2/util/transform.py) y
[util/blocks.py](../Depth-Anything-V2/depth_anything_v2/util/blocks.py). Las dimensiones se calcularon
leyendo el código; la tarea 4 (`developer_shapes.py`) las comprueba con forward hooks.

## Resumen del flujo de dimensiones

| Etapa | Salida |
|---|---|
| Imagen BGR de entrada | [480, 640, 3] uint8 |
| `image2tensor` | [1, 3, 518, 686] |
| Patch embedding + token CLS | [1, 1814, 384] |
| Capas 2, 5, 8, 11 del encoder | 4 × ([1, 1813, 384] + CLS [1, 384]) |
| De tokens a mapa espacial | 4 × [1, 384, 37, 49] |
| `projects` (1×1) | [1, 48 / 96 / 192 / 384, 37, 49] |
| `resize_layers` | [1,48,148,196], [1,96,74,98], [1,192,37,49], [1,384,19,25] |
| `layerX_rn` | los mismos tamaños, con 64 canales |
| Fusión | 37×49 → 74×98 → 148×196 → 296×392 (64 canales) |
| Head de salida | [1, 1, 518, 686] → `squeeze` → [1, 518, 686] |
| `infer_image` | [480, 640] float32, disparidad relativa |

---

## 1. Preprocesamiento: `image2tensor` ([dpt.py:196-221](../Depth-Anything-V2/depth_anything_v2/dpt.py#L196-L221))

| Paso | Operación | Salida |
|---|---|---|
| Entrada | imagen BGR de `load_nyu` | [480, 640, 3] uint8 |
| `cvtColor(BGR2RGB) / 255` | pasa a RGB y escala a [0, 1] | [480, 640, 3] float64 |
| `Resize` | redimensiona con interpolación bicúbica | [518, 686, 3] |
| `NormalizeImage` | resta la media y divide por la desviación estándar de ImageNet, por canal | [518, 686, 3] |
| `PrepareForNet` | transpone a canales primero y pasa a float32 | [3, 518, 686] |
| `unsqueeze(0)` + `.to(DEVICE)` | agrega la dimensión de batch | **[1, 3, 518, 686]** |

El paso clave es el cálculo del tamaño en `Resize.get_size`
([transform.py:62-107](../Depth-Anything-V2/depth_anything_v2/util/transform.py#L62-L107)):
- **Escalas:** `scale_h = 518/480 = 1.079` y `scale_w = 518/640 = 0.809`.
- **Escala común:** con `lower_bound` y `keep_aspect_ratio`, ambos lados deben quedar en 518 o más, así
  que se usa la mayor de las dos (1.079) para los dos ejes.
- **Alto:** 480 · 1.079 = 518, que ya es múltiplo de 14 (37 · 14). Queda **518**.
- **Ancho:** 640 · 1.079 = 690.7, que se redondea al múltiplo de 14 más cercano: 49 · 14 = **686**.
- **Por qué múltiplos de 14:** el ViT corta la imagen en parches de 14×14 sin traslape. Los lados
  tienen que ser divisibles por 14 para que no sobren píxeles.
- **Detalle:** el redondeo a 686 deforma un poco la proporción (686/640 = 1.072 contra
  518/480 = 1.079). Es una distorsión menor al 1 %.

## 2. Encoder DINOv2: `get_intermediate_layers` ([dinov2.py:297-321](../Depth-Anything-V2/depth_anything_v2/dinov2.py#L297-L321))

vits es un ViT-S/14 con 12 bloques, `embed_dim=384` y 6 cabezas de atención de 64 dimensiones cada una.

### a) Tokenización (`prepare_tokens_with_masks`, [dinov2.py:212-231](../Depth-Anything-V2/depth_anything_v2/dinov2.py#L212-L231))

| Paso | Operación | Salida |
|---|---|---|
| `patch_embed` | Conv2d(3→384, kernel=14, stride=14): un vector por parche | [1, 384, 37, 49] → aplanado **[1, 1813, 384]** |
| Concatenar `cls_token` | agrega un token global al inicio | [1, 1814, 384] |
| `+ interpolate_pos_encoding` | suma el embedding de posición | [1, 1814, 384] |

- **Grilla de parches:** 518/14 = 37 parches de alto y 686/14 = 49 de ancho, o sea 37 · 49 = 1813
  tokens de parche.
- **Embeddings de posición:** se entrenaron para 518×518, es decir una grilla de 37×37 (1369 + 1
  tokens). Como esta imagen no es cuadrada, `interpolate_pos_encoding` los reinterpola con
  interpolación bicúbica a 37×49. Gracias a eso el modelo acepta cualquier proporción de imagen.

### b) Bloques Transformer

Cada uno de los 12 bloques recibe y entrega **[1, 1814, 384]**.
- Dentro de cada bloque: LayerNorm → atención multi-cabeza → suma residual; luego LayerNorm → MLP
  (384→1536→384) → suma residual.
- **Un ViT no cambia la resolución.** Todos los bloques trabajan con la misma grilla de 37×49.

### c) Qué capas usa y qué entrega

- `intermediate_layer_idx['vits'] = [2, 5, 8, 11]`
  ([dpt.py:164-169](../Depth-Anything-V2/depth_anything_v2/dpt.py#L164-L169)): las salidas de los
  bloques 3, 6, 9 y 12, repartidas cada 3 bloques y terminando en el último.
- A cada una se le aplica `self.norm` (LayerNorm) y se separa en:
  - tokens de parche: `out[:, 1:]` → **[1, 1813, 384]**
  - token CLS: `out[:, 0]` → **[1, 384]**
- Con `return_class_token=True`, el resultado es una tupla de 4 pares `(parches, cls)`.

### ¿Por qué varias capas?

- Una CNN produce mapas a varias resoluciones de forma natural, pero un ViT tiene una sola resolución
  en todas sus capas. Lo que sí cambia con la profundidad es el **contenido**:
  - **Capas tempranas (2, 5):** información local y de bajo nivel, como bordes y texturas. Sirven para
    que la profundidad tenga contornos nítidos.
  - **Capas profundas (8, 11):** información global y semántica, por ejemplo "esto es una pared y está
    atrás". Sirven para la estructura general de la escena.
- DPT combina las dos cosas: lleva cada capa a una resolución distinta (las tempranas a más
  resolución, las profundas a menos) para armar una **pirámide multiescala**, como la de una CNN.
- vitl, con 24 bloques, usa [4, 11, 17, 23], con la misma idea de repartirlas a lo largo de la red.

## 3. Head DPT: `DPTHead.forward` ([dpt.py:117-150](../Depth-Anything-V2/depth_anything_v2/dpt.py#L117-L150))

### a) De tokens a mapa espacial ([dpt.py:119-127](../Depth-Anything-V2/depth_anything_v2/dpt.py#L119-L127))

- Como `use_clstoken=False` (el valor por defecto, y `model_configs` no lo cambia), el token CLS **se
  descarta**: `x = x[0]`.
- `permute + reshape` reordena [1, 1813, 384] → [1, 384, 1813] → **[1, 384, 37, 49]**, es decir,
  devuelve los tokens a su posición en la grilla.

### b) Proyecciones (`projects`, Conv2d 1×1)

Solo cambian el número de canales.

| Capa | Salida |
|---|---|
| 0 (bloque 2) | [1, 48, 37, 49] |
| 1 (bloque 5) | [1, 96, 37, 49] |
| 2 (bloque 8) | [1, 192, 37, 49] |
| 3 (bloque 11) | [1, 384, 37, 49] |

### c) Capas de resize (`resize_layers`)

Aquí se arma la pirámide.

| Capa | Operación | Salida | Escala respecto de la entrada de 518×686 |
|---|---|---|---|
| 0 | ConvTranspose2d(k=4, s=4): sube ×4 | **[1, 48, 148, 196]** | 1/3.5 |
| 1 | ConvTranspose2d(k=2, s=2): sube ×2 | **[1, 96, 74, 98]** | 1/7 |
| 2 | Identity: no cambia | **[1, 192, 37, 49]** | 1/14 |
| 3 | Conv2d(k=3, s=2, p=1): baja ×2 | **[1, 384, 19, 25]** | 1/28 |

- En la capa 3, el tamaño sale de ⌊(37 + 2 − 3)/2⌋ + 1 = 19 y ⌊(49 + 2 − 3)/2⌋ + 1 = 25. Con una
  grilla impar el resultado se redondea hacia arriba, por eso 19×25 y no 18.5×24.5.
- Las capas con poca información semántica tienen más resolución y menos canales; las capas profundas
  tienen menos resolución y más canales.

### d) `layerX_rn` (Conv2d 3×3 sin bias, [blocks.py:20-24](../Depth-Anything-V2/depth_anything_v2/util/blocks.py#L20-L24))

Llevan los cuatro niveles a `features = 64` canales para poder sumarlos después. Salidas:
[1, 64, 148, 196], [1, 64, 74, 98], [1, 64, 37, 49] y [1, 64, 19, 25].

### e) Bloques de fusión (`FeatureFusionBlock`, [blocks.py:123-148](../Depth-Anything-V2/depth_anything_v2/util/blocks.py#L123-L148))

- Cada bloque hace lo siguiente:
  1. Si recibe dos entradas, suma el camino que viene de abajo con el nivel actual, después de pasar
     este último por `resConfUnit1`.
  2. Aplica `resConfUnit2`.
  3. Hace interpolación bilineal hasta el tamaño del siguiente nivel.
  4. Aplica una Conv2d 1×1 (`out_conv`), de 64 a 64 canales.
- `ResidualConvUnit` calcula x + conv(ReLU(conv(ReLU(x)))). Es residual y no cambia el tamaño; vits no
  usa BatchNorm (`use_bn=False`).
- El recorrido va de lo más grueso (semántica) a lo más fino (detalle):

| Bloque | Entradas | Interpola a | Salida |
|---|---|---|---|
| `refinenet4` | `layer4_rn` [19×25], solo una entrada | tamaño de `layer3_rn` | **[1, 64, 37, 49]** |
| `refinenet3` | `path_4` + `layer3_rn` | tamaño de `layer2_rn` | **[1, 64, 74, 98]** |
| `refinenet2` | `path_3` + `layer2_rn` | tamaño de `layer1_rn` | **[1, 64, 148, 196]** |
| `refinenet1` | `path_2` + `layer1_rn` | sin `size`: `scale_factor=2` | **[1, 64, 296, 392]** |

### f) Head de salida ([dpt.py:146-148](../Depth-Anything-V2/depth_anything_v2/dpt.py#L146-L148))

| Paso | Operación | Salida |
|---|---|---|
| `output_conv1` | Conv 3×3, 64→32 canales | [1, 32, 296, 392] |
| `F.interpolate` | bilineal a (37·14, 49·14) | **[1, 32, 518, 686]**, el tamaño de la entrada a la red |
| `output_conv2` | Conv 3×3 (32→32) → ReLU → Conv 1×1 (32→1) → ReLU | **[1, 1, 518, 686]** |

Después, `DepthAnythingV2.forward`
([dpt.py:176-184](../Depth-Anything-V2/depth_anything_v2/dpt.py#L176-L184)) aplica otra `F.relu` y
`squeeze(1)`, y queda **[1, 518, 686]**. Esa ReLU extra es redundante en el modelo relativo, porque el
head ya termina en ReLU. La salida es ≥ 0 porque es **disparidad**, no profundidad.

## 4. Interpolación final en `infer_image` ([dpt.py:187-194](../Depth-Anything-V2/depth_anything_v2/dpt.py#L187-L194))

| Paso | Salida |
|---|---|
| `depth[:, None]` (vuelve a agregar el canal, porque `F.interpolate` necesita 4 dimensiones) | [1, 1, 518, 686] |
| `F.interpolate(..., (480, 640), bilinear, align_corners=True)` | [1, 1, 480, 640] |
| `[0, 0]` + `.cpu().numpy()` | **[480, 640] float32** |

La salida vuelve al tamaño original píxel a píxel, así que se compara directamente con `depth_gt` y
`valid` de `load_nyu`.

---

## Detalles para la presentación

- **Nombres cambiados:** en `prepare_tokens_with_masks`, la línea `B, nc, w, h = x.shape` llama `w` a
  la altura y `h` al ancho. Están al revés, pero se usan de forma consistente y el resultado es
  correcto.
- **Token CLS:** se calcula pero no se usa en este modelo. Por eso la rama `readout_projects` del código
  no se activa.
- **Dos interpolaciones al final:** primero se sube a 518×686 dentro del head, que es el tamaño de la
  entrada a la red, y luego se baja a 480×640 en `infer_image`, que es el tamaño de la imagen original.
