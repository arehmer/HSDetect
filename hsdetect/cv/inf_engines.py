"""
InferenceEngine: a list of engines run frame by frame with .step(frame). An
Update step feeds outputs of the current frame back into an engine with state
(e.g. BackgroundSub) for the next frame.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import inspect
import logging
import re
import sys
from pathlib import Path


from hsdetect import build_engine, Engine

logger = logging.getLogger(__name__)

IS_ENGINE_MODULE = True

def build_inference_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'InferenceEngine':
        return InferenceEngine(**kwargs)
    elif name == 'Update':
        return Update(**kwargs)
    else:
        raise TypeError(f'Unknown Inference Engine {name}!')


import ast       
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

# ---- platform path translation ---------------------------------------------
# A saved pipeline carries the filesystem path of the Keras model, written by
# whichever machine last called save(): Windows stores 'H:/dir/model.keras',
# a WSL/Linux mount of that same drive stores '/mnt/H/dir/model.keras'. A dict
# written on one platform therefore cannot be built on the other without
# translation -- InferenceEngine.remap_paths() does that, and the two patterns
# plus the single-path helper live out here so they are testable on their own.

_WIN_DRIVE = re.compile(r'^([A-Za-z]):[/\\]')
_WSL_MOUNT = re.compile(r'^/mnt/([A-Za-z])(?=/|$)')


def _engine_param_name(entry):
    """Name of an entry of params['engines']: a parameter dict or a built
    Engine.
    """
    if isinstance(entry,dict):
        return entry.get('name')
    return getattr(entry,'name',None)


def _remap_path(path: str, to_windows: bool) -> str:
    """Translates a path between 'X:/...' and '/mnt/X/...'; a path not in the
    other form is returned unchanged. The drive letter keeps its case
    towards /mnt and is upper-cased towards Windows.
    """
    if to_windows:
        match = _WSL_MOUNT.match(path)
        if match is None:
            return path
        return match.group(1).upper() + ':/' + path[match.end():].lstrip('/')

    match = _WIN_DRIVE.match(path)
    if match is None:
        return path
    return '/mnt/' + match.group(1) + '/' + path[match.end():].replace(chr(92),'/')


class InferenceEngine(Engine):
    """Runs a list of engines frame by frame.

    Each engine's 'inputs' map its argument names to a source: 'sensor' (the
    frame given to step()), a name in 'sources' or an earlier engine. An
    engine whose required input is None (e.g. BackgroundSub before its
    background exists) is skipped and its result is None.
    """
    
    name = 'InferenceEngine'
    
    def __init__(self,**attr_dict:dict):

        if 'SensorType' not in attr_dict:
            raise ValueError('InferenceEngine parameters need a SensorType.')
        self.SensorType = attr_dict.pop('SensorType')
        self.sources = attr_dict.pop('sources', [])

        # Store the list of engines as an attribute
        self.engines = attr_dict.pop('engines',None)
    
        # Make sure every passed engine is a valid engien
        self._check_engines()
        
        # Bookkeeping
        self._frame_idx = 0  

                
    @property
    def sources(self) -> list:
        """Names of the values step() takes besides the frame."""
        return self._sources

    @sources.setter
    def sources(self, sources: list):
        self._sources = list(sources)

    @property
    def engines(self):
        return self._engines
    
    @engines.setter
    def engines(self,engines:list):
        
        # Type check
        if not isinstance(engines, list):
            raise TypeError(f'Expected engines to be {list}, but received{type(engines)}.')
        
        # List for storing built_engines
        built_engines = []
        
        for engine in engines:

            if isinstance(engine,dict):
                params = dict(engine)
                inputs = params.pop('inputs', None)
                engine = build_engine(**self._with_sensor_type(params))
            elif isinstance(engine,Engine):
                self._check_sensor_type(engine.name, getattr(engine, 'SensorType', None))
                inputs = getattr(engine, 'inputs', None)
            else:
                raise Exception(f'Engine {engine} not recognized.')
            if not isinstance(inputs, dict):
                raise ValueError(f"Engine {engine.name} needs 'inputs', a dict "
                                 f"of argument name -> source.")
            engine.inputs = dict(inputs)
            built_engines.append(engine)
        
        # Assign built engines to member attribute
        self._engines = built_engines
        
        # Build or rebuild the inference pipeline
        self._build_inference_pipeline()

    def _check_sensor_type(self, name: str, SensorType):
        if SensorType is not None and SensorType != self.SensorType:
            raise ValueError(f'Engine {name} has SensorType {SensorType}, '
                             f'the pipeline has SensorType {self.SensorType}.')

    def _with_sensor_type(self, params: dict) -> dict:
        """Engine parameters with the pipeline's SensorType."""
        self._check_sensor_type(params['name'], params.get('SensorType'))
        return {**params, 'SensorType': self.SensorType}

    def check_frame(self, frame: np.ndarray) -> np.ndarray:
        """The frame as uint16; raises unless it is a numeric array of the
        sensor size.
        """
        size = self._tparray._npsize
        if not isinstance(frame, np.ndarray) or frame.shape != tuple(size):
            shape = frame.shape if isinstance(frame, np.ndarray) else type(frame)
            raise ValueError(f'Frame {shape} does not match the pipeline, which '
                             f'expects {tuple(size)} for SensorType {self.SensorType}.')
        if not np.issubdtype(frame.dtype, np.number):
            raise TypeError(f'Frame has dtype {frame.dtype}, expected a numeric array.')
        return frame.astype(np.uint16, copy=False)

    @property
    def engine_names(self) -> list:
        """Engine names in execution order."""
        return list(self._inference_pipeline.keys())

    def get_engine(self, name: str) -> Engine:
        """The engine called name; raises KeyError listing engine_names if
        there is none and TypeError for a non-string name.
        """
        if not isinstance(name, str):
            raise TypeError(f'Engine name must be {str}, received '
                            f'{type(name)}. Engines are looked up by name, '
                            f'not by position -- see self.engine_names.')

        try:
            return self._inference_pipeline[name]
        except KeyError:
            # from None: the bare KeyError('BackgroundSub') of the dict lookup
            # adds nothing to the message built here.
            raise KeyError(f"No engine named '{name}' in this pipeline. "
                           f"Available engines, in execution order: "
                           f"{self.engine_names}.") from None

    def __getitem__(self, name: str) -> Engine:
        """Shorthand for get_engine(). To iterate, use self.engines."""
        return self.get_engine(name)

    # Engine parameters that hold a filesystem path, and therefore have to be
    # translated when a saved pipeline moves between Windows and Linux. An
    # engine that is not listed here is left alone; add an entry when another
    # engine starts carrying a path.
    PATH_PARAMS = {'DLEngine': ('dl_model',)}

    @classmethod
    def remap_paths(cls, params: dict, platform: str = None) -> dict:
        """Translates the paths named in PATH_PARAMS of a saved parameter dict
        to platform (spelled like sys.platform, default this process's), in
        place, and returns the dict:

            inf_engine = build_engine(**InferenceEngine.remap_paths(params))

        Paths already in the target form stay unchanged; a translated path
        that does not exist is logged as a warning.
        """
        if platform is None:
            platform = sys.platform

        to_windows = platform.startswith('win')

        # Validated here, once, rather than relying on get_engine_params()
        # below -- whose KeyError this method deliberately treats as "that
        # engine is not in this pipeline".
        if not isinstance(params,dict):
            raise TypeError(f'Expected a saved parameter dict ({dict}), '
                            f'received {type(params)}.')

        if 'engines' not in params:
            raise KeyError("Parameter dict carries no 'engines' key, so it is "
                           'not an InferenceEngine.save() result. Its keys '
                           f'are: {sorted(params.keys())}.')

        present = {_engine_param_name(entry) for entry in params['engines']
                   if isinstance(entry,dict)}

        for engine_name, keys in cls.PATH_PARAMS.items():

            if engine_name not in present:
                continue

            engine_params = cls.get_engine_params(params,engine_name)

            for key in keys:

                path = engine_params.get(key)

                # Not every pipeline carries a path here: dl_model is None
                # before a model is set, and may be a live keras model.
                if not isinstance(path,str):
                    continue

                remapped = _remap_path(path,to_windows)

                if remapped != path:
                    engine_params[key] = remapped
                    logger.info("Remapped %s.%s for platform '%s': %s -> %s",
                                engine_name,key,platform,path,remapped)

                if not Path(engine_params[key]).exists():
                    logger.warning('%s.%s does not exist on this platform: %s',
                                   engine_name,key,engine_params[key])

        return params

    @staticmethod
    def get_engine_params(params: dict, name: str) -> dict:
        """Parameter dict of the engine called name in a saved parameter dict.
        Not a copy, so changes write through to params. Raises KeyError if
        there is none, ValueError if several have that name and TypeError
        for an already built engine.
        """
        if not isinstance(name, str):
            raise TypeError(f'Engine name must be {str}, received '
                            f'{type(name)}. Engines are looked up by name, '
                            'not by position.')

        if not isinstance(params, dict):
            raise TypeError(f'Expected a saved parameter dict ({dict}), '
                            f'received {type(params)}.')

        try:
            engines = params['engines']
        except KeyError:
            raise KeyError("Parameter dict carries no 'engines' key, so it is "
                           'not an InferenceEngine.save() result. Its keys '
                           f'are: {sorted(params.keys())}.') from None

        # Entries are parameter dicts after save(), but build_engine() also
        # accepts already-built Engines in that list, so _engine_param_name()
        # reads the name off either and the type check below produces the
        # better message.
        matches = [entry for entry in engines
                   if _engine_param_name(entry) == name]

        if not matches:
            raise KeyError(f"No engine named '{name}' in this parameter dict. "
                           'Engines it carries, in execution order: '
                           f'{[_engine_param_name(entry) for entry in engines]}.')

        if len(matches) > 1:
            raise ValueError(f"{len(matches)} engines named '{name}' in this "
                             'parameter dict -- a name has to identify one '
                             'engine, since the built pipeline is keyed by '
                             'it. Give them distinct names.')

        if not isinstance(matches[0],dict):
            raise TypeError(f"Engine '{name}' in this parameter dict is an "
                            f'already-built {type(matches[0])}, not a '
                            'parameter dict. Build the pipeline and use '
                            'InferenceEngine.get_engine() instead.')

        return matches[0]

    def __call__(self, frame, frame_idx = None, **kwargs):
        return self.step(frame,
                         frame_idx,
                         **kwargs)
        
        

    def save(self):
        params = super().save()
        params.pop('engine_names')
        for engine, engine_params in zip(self.engines, params['engines']):
            engine_params.pop('SensorType', None)
            engine_params['inputs'] = dict(engine.inputs)
        return params

    def step(self,
             frame : np.ndarray,
             frame_idx : int = None,
             **sources):
        """Runs all engines on the frame. sources are the values named in
        'sources', e.g. gt=boxes. Returns every engine's output by name,
        plus 'sensor' and the sources.
        """
        if set(sources) != set(self.sources):
            raise ValueError(f'step() needs the sources {sorted(self.sources)}, '
                             f'got {sorted(sources)}.')
        frame_idx = self._frame_idx if frame_idx is None else frame_idx
        frame = self.check_frame(frame)

        inference = {'sensor': {'frame': frame, 'idx': frame_idx}, **sources}
        for engine_name,engine in self._inference_pipeline.items():
            args = {arg: inference[source] for arg, source in engine.inputs.items()}
            if any(args[arg] is None for arg in self._required[engine_name]):
                inference[engine_name] = None
                continue
            try:
                inference[engine_name] = engine(**args)
            except Exception:
                logger.exception("Engine %s failed", engine_name)
                raise

        self._frame_idx += 1
        return inference
    

    def _build_inference_pipeline(self) -> None:
        
        # The inference pipeline is just an ordered dict of engines
        self._inference_pipeline = {engine.name : engine for engine in self.engines}
        for engine in self.engines:
            if isinstance(engine, Update):
                engine.bind(self._inference_pipeline)
        
        self._check_inputs()

    def _check_inputs(self) -> None:
        """Checks each engine's inputs against its __call__ (the target's
        update() for Update): all arguments without default given, none
        unknown, each from 'sensor', a source or an earlier engine.
        """
        available = {'sensor', *self.sources}
        self._required = {}
        for engine in self.engines:
            if engine.name in available:
                raise ValueError(f"Engine name '{engine.name}' is used twice "
                                 f"or is 'sensor' or a source.")
            func = engine.target_engine.update if isinstance(engine, Update) else engine.__call__
            params = [p for p in inspect.signature(func).parameters.values()
                      if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            accepted = {p.name for p in params}
            required = {p.name for p in params if p.default is p.empty}
            self._required[engine.name] = required
            given = set(engine.inputs)
            if not required <= given or not given <= accepted:
                raise ValueError(f'Engine {engine.name} needs the inputs '
                                 f'{sorted(required)} and accepts {sorted(accepted)}, '
                                 f'got {sorted(given)}.')
            for arg, source in engine.inputs.items():
                if source not in available:
                    raise ValueError(f"Input '{arg}' of engine {engine.name} comes "
                                     f"from '{source}', which is neither 'sensor', "
                                     f"a source nor an engine before it.")
            available.add(engine.name)

    def _check_engines(self):
        
        for engine in self.engines:
            
            # Check if engine has name attribute
            if not hasattr(engine,'name'):
                raise ValueError(f'{engine} has no attribute "name".')
                
            # Check if engine has a call function
            if not hasattr(engine,'__call__'):
                raise ValueError(f'{engine} has no attribute "__call__"')
            
            if not callable(engine.__call__):
                raise ValueError(f'engine.call is not callable but {type(engine.call)}')


class Update(Engine):
    """Calls update() of the target engine with its inputs, to carry outputs
    of the current frame over to the next one. Has no output."""

    name = 'Update'

    def __init__(self, target: str, SensorType=None):
        self.SensorType = SensorType
        self.target = target
        self.target_engine = None

    @property
    def target(self) -> str:
        """Name of the engine to update; it has to come before this step."""
        return self._target

    @target.setter
    def target(self, target: str):
        self._target = target

    def bind(self, engines: dict) -> None:
        """Looks up the target among the pipeline's engines (name -> engine)."""
        names = list(engines)
        if self.target not in names or names.index(self.target) > names.index(self.name):
            raise ValueError(f"Update target '{self.target}' is not an engine "
                             f"before the Update step.")
        target = engines[self.target]
        if not callable(getattr(target, 'update', None)):
            raise ValueError(f"Update target '{self.target}' has no update().")
        self.target_engine = target

    def __call__(self, **inputs):
        self.target_engine.update(**inputs)
