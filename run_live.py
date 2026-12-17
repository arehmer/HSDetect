# -*- coding: utf-8 -*-
"""
Shows the dK stream of a HTPA device connected via USB or UDP, optionally
with the results of a detection pipeline.

The pipeline is the engine parameter file (.json) in a model folder, e.g. an
HSv01 tracktor or an InferenceEngine (YOLO detection, optionally followed by
the PatchPoseClassifier).

Usage:
    python run_live.py --usb                 # stream only, no model
    python run_live.py --model ExamplePipelines/DetectionClassify --usb ABC123
    python run_live.py --model ExamplePipelines/HSv01 --udp 192.168.240.80

--model is relative to this script (or absolute); without it the frames
are shown unprocessed. --usb without a serial number uses the first device
found.

Press q or Esc in the window, or close it, to stop.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from hspy.tparray import TPArray

from hsdetect import build_engine
from hsdetect.cv.tracktors import Tracktor
from hsdetect.engine_io import find_engine_params_file, load_engine_params

HERE = Path(__file__).resolve().parent
DISPLAY_WIDTH = 640     # approximate window width [px]
WINDOW = 'HSDetect'

# BGR colors
GREEN, RED, GRAY, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (160, 160, 160), (0, 255, 255), (255, 255, 255)


class Pipeline:
    """Engine built from the parameter file in a model folder, with one call
    per frame returning (frame to show, boxes). bgsub: frame minus background
    of the last call, None without a valid background."""

    BACKGROUND_ENGINES = ('BackgroundSub', 'BackSub')

    def __init__(self, folder: Path):
        self.folder = folder
        self.engine = build_engine(**load_engine_params(find_engine_params_file(folder)))
        self.is_tracktor = isinstance(self.engine, Tracktor)
        self.SensorType = self.engine.SensorType
        self.bgsub = None

    def __call__(self, frame: np.ndarray, idx: int):
        if self.is_tracktor:
            res = self.engine.process({'frame': frame, 'idx': idx})
            bg = res.get('bg')
            self.bgsub = None if bg is None else \
                np.asarray(res['frame_pre'], np.float32) - bg
            return res['frame_pre'], res['detections']
        res = self.engine(frame, idx)
        sub = next((res[n] for n in self.BACKGROUND_ENGINES if res.get(n) is not None), None)
        self.bgsub = None if sub is None else sub['frame']
        last = self.engine.engine_names[-1]
        boxes = res[last]
        if boxes is not None and 'pose_score' in boxes:
            # pose_score is P(lying) - threshold of the classifier
            threshold = self.engine.get_engine(last).threshold
            boxes = boxes.assign(pose_prob=boxes['pose_score'] + threshold)
        return frame, boxes


def box_style(box) -> tuple:
    """Color, text above the box (detection) and text inside it
    (classification) of one box, depending on which engine produced it."""
    if hasattr(box, 'track'):                   # HSv01 track
        return (GREEN if box.confirmed else GRAY), f'{box.track} {box.score:.1f}', ''
    detection = f'{box.conf:.2f}'
    if hasattr(box, 'pose_label'):              # YOLO + PatchPoseClassifier
        if box.pose_label == 1:
            return RED, detection, f'lying {box.pose_prob:.2f}'
        if box.pose_label == 0:
            return GREEN, detection, f'not lying {1 - box.pose_prob:.2f}'
        return GRAY, detection, '?'
    return YELLOW, detection, ''                # YOLO detection


def render(frame: np.ndarray, boxes, scale: int, header: str) -> np.ndarray:
    """Color-mapped, magnified frame with the boxes (if any) and a header line."""
    valid = frame[frame > 0] if np.any(frame > 0) else frame
    lo, hi = np.percentile(valid, (10, 99.5))
    img = np.clip((frame.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255)
    img = cv2.applyColorMap(img.astype(np.uint8), cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    for box in ([] if boxes is None else boxes.itertuples()):
        color, above, inside = box_style(box)
        xtl, ytl = int(round(box.xtl * scale)), int(round(box.ytl * scale))
        xbr, ybr = int(round(box.xbr * scale)) - 1, int(round(box.ybr * scale)) - 1
        cv2.rectangle(img, (xtl, ytl), (xbr, ybr), color, 2)
        # Above the box, or at the top edge of the image if there is no room
        cv2.putText(img, above, (xtl, max(ytl - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(img, inside, (xtl + 4, ytl + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(img, header, (5, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    return img


def open_device(args):
    """Driver of the device chosen by --usb / --udp (not yet opened as context)."""
    if args.udp is not None:
        from hspy.drivers.udp import UDP_HTPA
        return UDP_HTPA(IP=args.udp)

    from hspy.drivers.usb import USB_HTPA
    serial = args.usb
    if not serial:
        serials = USB_HTPA.find_all_devices()
        if not serials:
            raise SystemExit('No HTPA USB device found.')
        serial = serials[0]
        time.sleep(USB_HTPA.RELEASE_DELAY_S)
    return USB_HTPA(serial_number=serial)


def main():
    parser = argparse.ArgumentParser(description='Live detection on a HTPA USB or UDP stream.')
    parser.add_argument('--model', default=None,
                        help='Model folder with the engine parameter file (.json), '
                             'relative to this script or absolute. Without it the '
                             'frames are shown unprocessed.')
    camera = parser.add_mutually_exclusive_group(required=True)
    camera.add_argument('--usb', nargs='?', const='', metavar='SERIAL',
                        help='Device via USB; without SERIAL the first device found.')
    camera.add_argument('--udp', metavar='IP', help='Device via UDP with this IP.')
    args = parser.parse_args()

    pipeline = None
    if args.model is not None:
        folder = HERE / args.model
        if not folder.is_dir():
            raise SystemExit(f'Model folder {folder} not found.')
        pipeline = Pipeline(folder)
        expected = TPArray(SensorType=pipeline.SensorType)

    with open_device(args) as device:
        if pipeline is None:
            expected = TPArray(ArrayType=device.ArrayType)
        elif device.ArrayType != expected.ArrayType:
            raise SystemExit(f'Device has ArrayType {device.ArrayType} '
                             f'({device.width}x{device.height}), the model is made for '
                             f'ArrayType {expected.ArrayType} '
                             f'({expected.width}x{expected.height}).')
        scale = max(1, DISPLAY_WIDTH // expected.width)
        name = 'no model' if pipeline is None else pipeline.folder.name
        print(f'{device}, {name}')

        device.start_stream()           # pixel values in dK
        try:
            idx, t_last, fps = 0, time.perf_counter(), 0.0
            while True:
                data = device.acquire_frame()
                frame = np.asarray(data['frame'], np.uint16).reshape(data['shape'])
                if pipeline is None:
                    shown, boxes = frame, None
                else:
                    shown, boxes = pipeline(frame, idx)
                idx += 1

                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
                t_last = now

                header = f'{name}  {fps:.1f} fps'
                cv2.imshow(WINDOW, render(shown, boxes, scale, header))
                key = cv2.waitKey(1) & 0xFF
                closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                if key in (ord('q'), 27) or closed:
                    break
        finally:
            device.stop_stream()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
