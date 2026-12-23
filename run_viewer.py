# -*- coding: utf-8 -*-
"""
Viewer for the stream of a HTPA device (USB or UDP) or a recorded .h5 file,
with the results of a pipeline. Live, a switch changes between running the
pipeline and recording videos to .h5.

Usage:
    python run_viewer.py --usb [SERIAL] [--model FOLDER]
    python run_viewer.py --udp [IP] [--model FOLDER]
    python run_viewer.py --file video.h5 [--model FOLDER]

--udp without an IP uses the only device answering a broadcast. Controls:
see viewer/app.py.
"""

import argparse
import sys
from pathlib import Path

from hspy.tparray import TPArray

from viewer.app import Viewer
from viewer.pipeline import Pipeline
from viewer.sources import FileSource, open_udp, open_usb

HERE = Path(__file__).resolve().parent
RECORD_DIR = HERE / 'RecordedVideos'


def main():
    parser = argparse.ArgumentParser(description='Live view, recording and playback '
                                                 'of HTPA frames with a pipeline.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--usb', nargs='?', const='', metavar='SERIAL',
                        help='device via USB; without SERIAL the first one found')
    source.add_argument('--udp', nargs='?', const='', metavar='IP',
                        help='device via UDP; without IP the only one answering '
                             'a broadcast')
    source.add_argument('--file', type=Path, metavar='H5', help='recorded .h5 file')
    parser.add_argument('--model', default=None,
                        help='folder with the engine parameter file (.json), relative '
                             'to this script or absolute; without it no pipeline runs')
    parser.add_argument('--out', type=Path, default=RECORD_DIR,
                        help='folder of the recordings (default: %(default)s)')
    args = parser.parse_args()

    pipeline, make_pipeline, model_name = None, None, 'no model'
    if args.model is not None:
        folder = HERE / args.model
        if not folder.is_dir():
            sys.exit(f'error: model folder {folder} not found')

        def make_pipeline():
            return Pipeline(folder)

        pipeline, model_name = make_pipeline(), folder.name

    try:
        if args.file is not None:
            if not args.file.is_file():
                sys.exit(f'error: {args.file} not found')
            src = FileSource(args.file)
        elif args.usb is not None:
            src = open_usb(args.usb or None, args.out)
        else:
            src = open_udp(args.udp or None, args.out)
    except Exception as e:          # no device found, not answering, unreadable file
        sys.exit(f'error: {e}')

    try:
        if pipeline is not None:
            sensor = TPArray(SensorType=pipeline.SensorType)
            if src.ArrayType is not None:
                fits = src.ArrayType == sensor.ArrayType
            else:
                fits = (src.width, src.height) == (sensor.width, sensor.height)
            if not fits:
                sys.exit(f'error: {src.name} has ArrayType {src.ArrayType} '
                         f'({src.width}x{src.height}), the model is made for ArrayType '
                         f'{sensor.ArrayType} ({sensor.width}x{sensor.height})')
        if hasattr(src, 'start'):
            src.start()
        Viewer(src, pipeline, make_pipeline, model_name).run()
    finally:
        if hasattr(src, 'stop'):
            src.stop()          # stops the stream, saves an open recording
            saved = src.recorder.saved
            if saved is not None:
                print(f'last saved: {saved[0]} ({saved[1]} frames)')
        else:
            src.close()


if __name__ == '__main__':
    main()
