import argparse
from pathlib import Path

import cv2
import numpy as np

CAMERA_DIR = Path(__file__).resolve().parent / 'camera'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='0', help='same camera index or URL used with demo.py')
    parser.add_argument('--name', required=True, help='camera name: writes camera/K_<name>.txt')
    parser.add_argument('--pattern', type=int, nargs=2, default=[9, 6],
                        help='inner corners of the printed chessboard (columns rows); OpenCV pattern.png is 9 6')
    args = parser.parse_args()
    pattern = tuple(args.pattern)
    photos_dir = CAMERA_DIR / f'fotos_{args.name}'
    photos_dir.mkdir(parents=True, exist_ok=True)

    # 1) Capture, at the camera's default resolution (the same one demo.py reads). The board is detected live;
    # 'c' saves the clean frame only when the board was found
    window = 'Calibracion (c: guardar foto, q: calibrar y salir)'
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # FAST_CHECK returns quickly when there is no board, so the video stays fluid
        found, corners = cv2.findChessboardCorners(frame, pattern, flags=cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, pattern, corners, found)
        photos = list(photos_dir.glob('*.png'))
        cv2.putText(view, f'{len(photos)} fotos', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and found:
            # Next free number, not the photo count: after deleting bad photos the count is already a used name
            next_id = max((int(path.stem) for path in photos), default=-1) + 1
            cv2.imwrite(str(photos_dir / f'{next_id:02d}.png'), frame)
        if key in (ord('q'), 27):  # q or Esc
            break
    cap.release()
    cv2.destroyAllWindows()

    # 2) Calibration with every saved photo of this camera (also those of earlier sessions)
    # Board corners in board units (square side = 1, Z = 0). K does not depend on the real square size:
    # it only scales the translation of each board pose
    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    image_points = []
    for path in sorted(photos_dir.glob('*.png')):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        found, corners = cv2.findChessboardCorners(gray, pattern)
        # Refine the corners to sub-pixel accuracy
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        image_points.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria))
    h, w = gray.shape
    rms, K, dist, _, _ = cv2.calibrateCamera([board] * len(image_points), image_points, (w, h), None, None)

    # K is only valid at this resolution; the distortion is printed but not used (demo.py assumes a pinhole camera)
    print(f'{len(image_points)} fotos, resolucion {w}x{h}, error de reproyeccion RMS {rms:.3f} px')
    print('K =\n', K.round(2), '\ndistorsion =', dist.ravel().round(4))
    # Same format as the KITTI intrinsics: the 9 numbers of K in one line
    (CAMERA_DIR / f'K_{args.name}.txt').write_text(' '.join(f'{v:.4f}' for v in K.ravel()) + '\n')


if __name__ == '__main__':
    main()
