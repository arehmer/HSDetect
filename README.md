# HSDetect

Building blocks for person detection and tracking on Heimann Sensor
thermopile arrays (HTPA), read with [HSPy](https://github.com/arehmer/HSPy).

A pipeline is a chain of engines (preprocessing, proposals, features,
classifiers, postprocessing, trackers, ONNX models, decoders) defined in a
parameter file (`.json`). `build_engine()` builds it, `save()` returns its
parameters again. Two kinds of pipelines:

- **Detector / Tracktor**: classical engines, numpy and OpenCV only.
- **InferenceEngine**: deep learning models in ONNX format with pre- and
  postprocessing engines. Each engine lists its `inputs`: argument name ->
  `"sensor"` (the frame), a name from `"sources"` (further values passed to
  `step()`, e.g. `gt=boxes`) or the name of an earlier engine. An `Update`
  step passes values to `update()` of an earlier engine, e.g. the boxes
  that `BackgroundSub` keeps out of the background.

## Installation

With [uv](https://docs.astral.sh/uv/):

```
uv sync
```

## Usage

A pipeline processes one frame (uint16 array in dK) at a time:

```python
import numpy as np
from hspy.drivers.usb import USB_HTPA
from hsdetect import build_engine
from hsdetect.engine_io import load_engine_params, save_engine_params

pipeline = build_engine(**load_engine_params('my_pipeline/params.json'))

with USB_HTPA() as device:                       # first USB device found
    device.start_stream()                        # pixel values in dK
    for idx in range(100):
        data = device.acquire_frame()
        frame = np.asarray(data['frame'], np.uint16).reshape(data['shape'])

        # Detector / Tracktor
        boxes = pipeline.process({'frame': frame, 'idx': idx})['detections']
        # InferenceEngine: result of every engine, by engine name
        # boxes = pipeline(frame, idx)[pipeline.engine_names[-1]]

        print(boxes[['xtl', 'ytl', 'xbr', 'ybr']])  # pandas DataFrame
    device.stop_stream()

save_engine_params(pipeline.save(), 'my_pipeline/params_copy.json')
```

Paths in a parameter file (e.g. ONNX models) are relative to the file.

## Live view

`run_live.py` shows the stream of a sensor with the results of a pipeline:

```
uv run run_live.py --usb                                     # stream only
uv run run_live.py --model my_pipeline --usb                 # first USB device
uv run run_live.py --model my_pipeline --usb ABC123          # USB serial number
uv run run_live.py --model my_pipeline --udp 192.168.240.80
```

`--model` is a folder with a parameter file. The resolution of the sensor
must match the one the pipeline was made for. Press `q` or `Esc` to stop.

## Viewer

`run_viewer.py` shows a live sensor or a recorded `.h5` file with the
results of a pipeline (matplotlib window):

```
uv run run_viewer.py --usb [SERIAL] [--model my_pipeline]
uv run run_viewer.py --udp [IP] [--model my_pipeline]
uv run run_viewer.py --file video.h5 [--model my_pipeline]
```

`--udp` without an IP uses the only device answering a broadcast; if several
answer, they are listed. Live, a switch changes between **Stream** (frames
only), **Pipeline** (the pipeline runs) and **Record**: Start / Stop record
parts of one video, Save closes its `.h5` in `RecordedVideos/` (or `--out`). With
**Background** a new video begins with 30 background frames; **Delay**
waits before the background starts. For a pipeline with a background,
**Restart** rebuilds it after its own delay. A file is played back at the
frame rate of its recording. Further controls: top of `viewer/app.py`.

## Examples

`ExamplePipelines` contains example parameter files: HSv01 tracking (32x32)
and YOLO detection with pose classification (160x120).
ONNX models are not part of the repository; copy the `.onnx` files named in
a parameter file into its folder.

## License

MIT, see `LICENSE`.
