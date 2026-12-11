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
    """Name of one entry of a params['engines'] list, which is a parameter
    dict after save(), but may be an already-built Engine, since build_engine()
    accepts either."""
    if isinstance(entry,dict):
        return entry.get('name')
    return getattr(entry,'name',None)


def _remap_path(path: str, to_windows: bool) -> str:
    """Translate one path between 'X:/...' and '/mnt/X/...' form.

    Returns `path` unchanged when it is not in the other platform's form, so
    applying this twice, or to an already-correct path, is a no-op -- which is
    what makes remap_paths() idempotent.

    The drive letter's case is preserved on the way to /mnt, because mount
    points are case-sensitive and this project's is '/mnt/H', and upper-cased
    on the way to a drive spec, where Windows ignores case.

    Note that '/mnt/home/...' is not a drive: the pattern requires the
    component after /mnt to be a single letter.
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
    """Runs a list of engines frame by frame. Each engine's parameters
    contain 'inputs': its __call__ argument names mapped to a source, which
    is 'sensor' (the frame given to step()), a name in 'sources' (further
    values given to step(), e.g. ground truth boxes) or an engine before it.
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
        """The frame as uint16 after checking that it is a numeric array of
        the pipeline's sensor size."""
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
        """Names of this pipeline's engines, in the order they are executed.

        The names are the engines' `name` class attributes, which is also the
        key `Engine.save()` stores them under -- so the same name identifies an
        engine both in a built pipeline and in a saved parameter dict.
        """
        return list(self._inference_pipeline.keys())

    def get_engine(self, name: str) -> Engine:
        """Return the engine called `name`.

        Use this instead of indexing `self.engines`: a positional index
        silently returns the WRONG engine as soon as an engine is inserted into
        or removed from the chain, whereas a wrong name raises here, naming
        every engine the pipeline actually has.

        Parameters
        ----------
        name : str
            An engine's `name`, e.g. 'BackgroundSub' or
            'YOLO_EnDecode_Engine'. See `engine_names`.

        Raises
        ------
        TypeError
            If `name` is not a string. Deliberately not an index: this method
            exists to replace positional access, and silently accepting an int
            would defeat that.
        KeyError
            If no engine of that name is in the pipeline. The message lists
            `engine_names`, since the usual cause is a renamed or reordered
            chain.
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
        """`inf_engine['BackgroundSub']` -- shorthand for get_engine().

        Note that this does NOT make the pipeline iterable: get_engine()
        rejects the integer indices Python's legacy iteration protocol would
        pass, with the same TypeError iterating this object raised before this
        method existed. Iterate `self.engines` instead.
        """
        return self.get_engine(name)

    # Engine parameters that hold a filesystem path, and therefore have to be
    # translated when a saved pipeline moves between Windows and Linux. An
    # engine that is not listed here is left alone; add an entry when another
    # engine starts carrying a path.
    PATH_PARAMS = {'DLEngine': ('dl_model',)}

    @classmethod
    def remap_paths(cls, params: dict, platform: str = None) -> dict:
        """Translate the paths in a saved parameter dict to the platform this
        process is running on, IN PLACE, returning that same dict.

        Call it between loading a dict and building from it:

            params = pkl.load(open(path,'rb'))
            inf_engine = build_engine(**InferenceEngine.remap_paths(params))

        Which parameters are paths is declared once, by PATH_PARAMS, so no
        caller has to name them or index params['engines'] -- which is the
        point: hand-rolled copies of this translation tend to cover one
        direction and silently no-op in the other.

        Because _remap_path() leaves a path that is already in the running
        platform's form untouched, this is idempotent and safe to call on a
        freshly saved dict.

        An engine named in PATH_PARAMS but absent from `params` is skipped
        rather than raised on, since the same call has to work for a chain
        without a DLEngine. So is an entry that is an already-built Engine
        rather than a parameter dict: its model is loaded already, and there
        is no path left to translate.

        A remapped path that does not exist is logged as a warning rather than
        raised on, because a dict may legitimately be prepared for another
        machine -- but it is the usual sign that the drive is not mounted
        where this expects it.

        Parameters
        ----------
        params : dict
            An `InferenceEngine.save()` result. Mutated in place.
        platform : str or None
            The platform to translate TO, spelled as `sys.platform` does;
            anything starting with 'win' counts as Windows. Defaults to this
            process's own platform. Pass it to prepare a dict for the other
            platform, or to test.

        Returns
        -------
        dict
            `params` itself, so the call can wrap a load.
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
        """Look an engine up by name in a SAVED parameter dict, i.e. before
        any engine has been built.

        The counterpart to get_engine(), for the other side of the pickle.
        `Engine.name` is a class attribute and `save()` stores it under the
        'name' key, so one and the same name identifies an engine in a built
        pipeline and in `InferenceEngine.save()`'s output -- which is what lets
        a caller drop positional indices into params['engines'] entirely.

        The entry is returned AS IS, not copied, so that writing to it writes
        through to `params`:

            InferenceEngine.get_engine_params(params,'DLEngine')['dl_model']                 = remapped_path
            inf_engine = build_engine(**params)

        That in-place edit is the whole point -- handing back a copy would turn
        such a remap into a silent no-op, which is a worse failure than the
        positional indexing this replaces.

        Parameters
        ----------
        params : dict
            A dict as produced by `InferenceEngine.save()`, i.e. carrying an
            'engines' list of per-engine parameter dicts. The whole dict, not
            its 'engines' value, so that callers never touch the structure.
        name : str
            The engine's `name`, e.g. 'DLEngine'.

        Returns
        -------
        dict
            That engine's parameter dict, still part of `params`.

        Raises
        ------
        TypeError
            If `params` is not a dict, `name` is not a string, or the entry
            found is an already-built Engine rather than a parameter dict (use
            get_engine() on the built pipeline for that).
        KeyError
            If `params` has no 'engines' key, or no engine of that name is in
            it -- the message lists the names that are.
        ValueError
            If several entries carry that name, since returning the first
            would silently hide the others.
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
        the parameter 'sources', e.g. gt=boxes. Returns the output of every
        engine by name, plus 'sensor' and the sources."""
        if set(sources) != set(self.sources):
            raise ValueError(f'step() needs the sources {sorted(self.sources)}, '
                             f'got {sorted(sources)}.')
        frame_idx = self._frame_idx if frame_idx is None else frame_idx
        frame = self.check_frame(frame)

        inference = {'sensor': {'frame': frame, 'idx': frame_idx}, **sources}
        for engine_name,engine in self._inference_pipeline.items():
            args = {arg: inference[source] for arg, source in engine.inputs.items()}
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

        # Fail here, rather than once a frame reaches the model, if the
        # preprocessing chain and the model disagree on the channel count
        self._check_input_channels()
        
                    
        
    def _check_input_channels(self) -> None:
        """Check the chain before any frame runs: a DLEngine needs NetInput
        with as many channels as the model input, and BackgroundSub
        (stack_raw = True) is there exactly when NetInput's 'bgsub' or
        BgBoxFilter uses it. Otherwise a mismatch shows up only as a
        per-frame exception inside the model.
        """
        bg_engine = self._inference_pipeline.get('BackgroundSub')
        net_input = self._inference_pipeline.get('NetInput')
        box_filter = self._inference_pipeline.get('BgBoxFilter')
        dl_engine = self._inference_pipeline.get('DLEngine')

        if box_filter is not None and bg_engine is None:
            raise ValueError('BgBoxFilter needs BackgroundSub.')
        if dl_engine is not None and net_input is None:
            raise ValueError('DLEngine needs NetInput in the chain.')
        if net_input is None:
            return

        uses_bg = 'bgsub' in net_input.channels or box_filter is not None
        if 'bgsub' in net_input.channels and bg_engine is None:
            raise ValueError("NetInput channel 'bgsub' needs BackgroundSub "
                             "with stack_raw = True.")
        if bg_engine is not None and not uses_bg:
            raise ValueError(f'NetInput channels {net_input.channels} do not '
                             f'use BackgroundSub and there is no BgBoxFilter, '
                             f'remove it from the chain.')
        if bg_engine is not None and not bg_engine.stack_raw:
            raise ValueError('NetInput after BackgroundSub needs '
                             'stack_raw = True.')

        model_shape = getattr(dl_engine, 'input_shape', None)
        if model_shape is not None and len(net_input.channels) != model_shape[-1]:
            raise ValueError(
                f'Channel mismatch between preprocessing and model: '
                f'NetInput emits {net_input.channels}, but the model was '
                f'built for {model_shape[-1]} channel(s) (input_shape '
                f'{tuple(model_shape)}).')

    def _check_inputs(self) -> None:
        """Each engine's inputs name the arguments of its __call__ (of the
        target's update() for Update), each coming from 'sensor', a source or
        an engine before it."""
        available = {'sensor', *self.sources}
        for engine in self.engines:
            if engine.name in available:
                raise ValueError(f"Engine name '{engine.name}' is used twice "
                                 f"or is 'sensor' or a source.")
            func = engine.target_engine.update if isinstance(engine, Update) else engine.__call__
            params = [p for p in inspect.signature(func).parameters.values()
                      if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            accepted = {p.name for p in params}
            required = {p.name for p in params if p.default is p.empty}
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
