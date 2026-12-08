import cv2
import numpy as np

from dataset import KITTI_IMAGES, ROOT

OUT_DIR = ROOT / 'agustin_depth_anything_v2' / 'resultados' / 'miniaturas_kitti'
PER_SHEET, COLS = 100, 5
THUMB_W = 400

# Contact sheets of the 1000 KITTI validation images, each thumbnail labeled with its index for load_kitti(idx)
OUT_DIR.mkdir(exist_ok=True)
for start in range(0, len(KITTI_IMAGES), PER_SHEET):
    thumbs = []
    for idx in range(start, start + PER_SHEET):
        image = cv2.imread(str(KITTI_IMAGES[idx]))
        thumb = cv2.resize(image, (THUMB_W, round(image.shape[0] * THUMB_W / image.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumb, (0, 0), (60, 24), (0, 0, 0), -1)
        cv2.putText(thumb, str(idx), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        thumbs.append(cv2.copyMakeBorder(thumb, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    rows = [np.hstack(thumbs[i:i + COLS]) for i in range(0, PER_SHEET, COLS)]
    cv2.imwrite(str(OUT_DIR / f'kitti_{start:03d}-{start + PER_SHEET - 1:03d}.jpg'), np.vstack(rows))
