import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import open3d as o3d
import torch

ROOT = Path(__file__).resolve().parents[2]
# My scripts (pseudo_lidar.py): Python only searches the folder of this script
sys.path.insert(0, str(ROOT / 'agustin_depth_anything_v2'))
# Metric copy of the model (head with Sigmoid * max_depth)
sys.path.insert(0, str(ROOT / 'Depth-Anything-V2' / 'metric_depth'))
from depth_anything_v2.dpt import DepthAnythingV2
from pseudo_lidar import box_distance, depth_to_points

# --model -> (checkpoint, max_depth in meters); both are Small (vits)
MODELS = {
    # Official indoor model (Hypersim), for the demo in a room
    'interior': (ROOT / 'Depth-Anything-V2' / 'metric_depth' / 'checkpoints' / 'depth_anything_v2_metric_hypersim_vits.pth', 20),
    # My KITTI fine-tuning (Part 2), for outdoor scenes
    'propio': (ROOT / 'agustin_depth_anything_v2' / 'checkpoints' / 'latest.pth', 80),
}
# Same device that image2tensor picks inside infer_image, so model and input end up together
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
CMAP = matplotlib.colormaps['Spectral']  # depth: near = red, far = blue (same as the failure-case figures)
OUT_DIR = ROOT / 'agustin_depth_anything_v2' / 'resultados' / 'demo'
CAMERA_DIR = Path(__file__).resolve().parent / 'camera'  # K_<name>.txt written by calibrate_camera.py


def draw_text(image, text, position):
    # White text with a black outline: readable on any background
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='0',
                        help='camera index (webcam) or video URL of a phone app, e.g. DroidCam: http://<ip>:4747/video')
    parser.add_argument('--model', choices=MODELS, default='interior')
    parser.add_argument('--input-size', type=int, default=252,
                        help='shorter side of the network input (518 in the paper); smaller runs faster on CPU')
    parser.add_argument('--camera', required=True,
                        help='name of the calibrated camera (camera/K_<name>.txt), at the resolution of --source')
    args = parser.parse_args()
    K = np.loadtxt(CAMERA_DIR / f'K_{args.camera}.txt').reshape(3, 3)  # same 9-number format as KITTI

    checkpoint, max_depth = MODELS[args.model]
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=max_depth)
    state = torch.load(checkpoint, map_location='cpu')
    # My checkpoint keeps the weights under 'model' (with optimizer and epoch); the official one is a plain state_dict
    model.load_state_dict(state['model'] if 'model' in state else state)
    model = model.to(DEVICE).eval()

    # Box drawn with the mouse: press, drag and release. The callback only stores the corners in window pixels
    window = 'Depth Anything V2 - demo (arrastra: caja, s: guardar, p: nube 3D, q: salir)'
    cv2.namedWindow(window)
    drag = {'start': None, 'corners': None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag['start'] = (x, y)
        if drag['start'] and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            drag['corners'] = (*drag['start'], x, y)
        if event == cv2.EVENT_LBUTTONUP:
            drag['start'] = None

    cv2.setMouseCallback(window, on_mouse)

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    fps, last = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        depth = model.infer_image(frame, args.input_size)  # meters, same H x W as the frame
        h, w = depth.shape

        # Colors normalized per frame (as in run_video.py); the range in meters is printed on the depth map
        lo, hi = depth.min(), depth.max()
        colored = (CMAP((depth - lo) / (hi - lo))[..., :3] * 255)[..., ::-1].astype(np.uint8)  # RGB -> BGR

        # FPS of the whole loop (capture + inference + display), smoothed so the number is readable
        now = time.perf_counter()
        fps, last = 0.9 * fps + 0.1 / (now - last), now
        view = frame.copy()  # overlays go on a copy: the saved frame stays clean
        draw_text(view, f'{fps:.1f} FPS', (10, 30))
        draw_text(colored, f'{lo:.1f} - {hi:.1f} m', (10, 30))

        # Distance to the boxed object, recomputed on every frame (live)
        box = None
        if drag['corners']:
            # Corners in any order; a box dragged into the depth map is cut at the right edge of the video
            xs = np.clip(sorted(drag['corners'][::2]), 0, w)
            ys = np.clip(sorted(drag['corners'][1::2]), 0, h)
            if xs[1] > xs[0] and ys[1] > ys[0]:  # a click without dragging selects no pixels
                box = (int(xs[0]), int(ys[0]), int(xs[1]), int(ys[1]))  # OpenCV drawing needs Python ints
                distance = box_distance(depth_to_points(depth, K), box)  # median Z inside the box
                for image in (view, colored):
                    cv2.rectangle(image, box[:2], box[2:], (0, 0, 0), 4)
                    cv2.rectangle(image, box[:2], box[2:], (255, 255, 255), 2)
                    draw_text(image, f'{distance:.2f} m', (box[0], max(box[1] - 10, 60)))

        display = np.hstack([view, colored])
        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q or Esc
            break
        if key == ord('p'):
            # Point cloud of the frozen frame, colored with the frame itself. draw_geometries blocks until its window
            # is closed, so the video stays frozen on this frame and resumes afterwards
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(depth_to_points(depth, K).reshape(-1, 3)))
            cloud.colors = o3d.utility.Vector3dVector(frame[..., ::-1].reshape(-1, 3) / 255)  # BGR -> RGB in [0, 1]
            # Camera frame has Y down and Z forward: flipping Y and Z shows the cloud upright, facing the viewer
            cloud.transform(np.diag([1, -1, -1, 1]))
            o3d.visualization.draw_geometries([cloud], window_name='Nube de puntos 3D (cierra la ventana para volver)')
        if key == ord('s') and box:
            # Frame, box and distance for the tape-measure validation: clean frame (can be re-run with another model
            # or input size) and the annotated view on screen (video with box and distance + depth map), for the report
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            name = time.strftime('%Y%m%d_%H%M%S') + '.png'
            cv2.imwrite(str(OUT_DIR / name), frame)
            cv2.imwrite(str(OUT_DIR / name.replace('.png', '_vista.png')), display)
            table = OUT_DIR / 'mediciones.csv'
            write_header = not table.exists()
            with open(table, 'a', newline='') as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(['image', 'model', 'input_size', 'x1', 'y1', 'x2', 'y2', 'distance_m'])
                writer.writerow([name, args.model, args.input_size, *box, f'{distance:.3f}'])
            print(f'{name}: {distance:.2f} m')
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
