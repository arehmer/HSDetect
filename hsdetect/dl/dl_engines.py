"""
DLEngine: runs the detection network, exported as ONNX, with ONNX Runtime.

The ONNX model (exported by AlexYoloPureSec, yolotiny.training.save_detector)
contains the box decoding. For one frame it returns

    (1, grid_h * grid_w * num_anchors, 5 + C)

rows ordered by (cell_y, cell_x, anchor): xtl, ytl, xbr, ybr, conf,
class_0 .. class_{C-1}, in pixels and with sigmoid applied. Thresholding and
NMS follow in YOLO_EnDecode_Engine.
"""
from pathlib import Path

import numpy as np

from hsdetect import Engine
from hsdetect.netinput import make_net_input

IS_ENGINE_MODULE = True

def build_dl_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'DLEngine':
        return DLEngine(**kwargs)
    else:
        raise TypeError(f'Unknown Inference Engine {name}!')


import ast
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]


class DLEngine(Engine):

    name = 'DLEngine'

    def __init__(self,
             SensorType:int,
             **attr_dict:dict):

        self.SensorType = SensorType
        self.dl_model = attr_dict.pop('dl_model')


    @property
    def dl_model(self):
        """Path of the ONNX model (str), None if no model is loaded."""
        return self._dl_model

    @dl_model.setter
    def dl_model(self,dl_model):
        self._session = None
        self._dl_model = None
        if dl_model is None:
            return
        if not isinstance(dl_model, (str, Path)) or Path(dl_model).suffix != '.onnx':
            raise ValueError(f'dl_model must be the path of an .onnx model, got {dl_model!r}.')

        import onnxruntime as ort
        self._session = ort.InferenceSession(str(dl_model),
                                             providers=['CPUExecutionProvider'])
        self._input_name = self._session.get_inputs()[0].name
        self._dl_model = Path(dl_model).as_posix()

    @property
    def input_shape(self) -> tuple:
        """Input shape of the model without the batch axis, e.g. (120, 160, 2)."""
        if self._session is None:
            return None
        return tuple(self._session.get_inputs()[0].shape[1:])

    def check_inputs(self, sources: dict) -> None:
        """Raises if the engine feeding net_input emits another number of
        channels than the model takes."""
        channels = getattr(sources.get('net_input'), 'channels', None)
        shape = self.input_shape
        if channels is not None and shape is not None and len(channels) != shape[-1]:
            raise ValueError(f'Channel mismatch between preprocessing and model: '
                             f'{sources["net_input"].name} emits {channels}, but the '
                             f'model takes {shape[-1]} channel(s) (input_shape {shape}).')

    def __call__(self, net_input):

        frame = net_input['frame']

        if frame is None:
            return None
        else:
            # make_net_input() casts to float32 and promotes a 2-D frame to
            # (H,W,1), as in training. A second channel, if any, arrives
            # already stacked and normalized from BackgroundSub. The batch
            # axis is added by indexing.
            frame = make_net_input(frame)[np.newaxis, ...]
            return self._session.run(None, {self._input_name: frame})[0]

    def save(self):
        return {'name': self.name,
                'SensorType': self.SensorType,
                'dl_model': self.dl_model}
