"""
inference.py

Constructs the missing inference-side pipeline: background subtraction ->
network (ONNX) -> decode -> background update, wired together so the SAME
per-frame step works for:

  1. Live/streaming data: call .step(frame) once per incoming raw frame.
  2. A whole AnnotatedVideo: .process_video(video) loops .step() over
     every frame in order, exactly as if they'd arrived live.

Background update convention at inference time
------------------------------------------------
During TRAINING, background.py's update_bg() is fed GROUND-TRUTH boxes
(see Section 3.2 of Vandersteegen et al., and how BackgroundModel.
_process_avideo() was originally sketched with a use_gt flag). At
INFERENCE time there is no ground truth -- so update_bg() is fed the
model's OWN decoded detections from that same step instead. This is a
self-referential loop: each frame's background is updated using what the
model just predicted, then that updated background is used to
background-subtract the NEXT incoming frame.

This module does not compute detection accuracy metrics (F1/AP against
ground truth, matching the paper's Table 1) -- it only produces
detections. See the note at the bottom of the accompanying explanation
for how that would build on top of this.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
import re
import sys
from pathlib import Path


try:
    from ..misc.annot import AnnotatedVideo, AnnotatedFrame
except:
    from hsdetect.annot.annot import AnnotatedVideo, AnnotatedFrame
    
from hsdetect import build_engine, Engine

logger = logging.getLogger(__name__)

IS_ENGINE_MODULE = True

def build_inference_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'InferenceEngine':
        return InferenceEngine(**kwargs)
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


class InferenceEngine:
    """Wraps a trained YOLOv2Tiny model and any number of pre- or post-
    processing engines into a frame-by-frame inference engine.
    """
    
    name = 'InferenceEngine'
    
    def __init__(self,**attr_dict:dict):

        
        # Store the list of engines as an attribute
        self.engines = attr_dict.pop('engines',None)  
    
        # Make sure every passed engine is a valid engien
        self._check_engines()
        
        # Bookkeeping
        self._frame_idx = 0  

                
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
                built_engines.append(build_engine(**engine))
            elif isinstance(engine,Engine):
                built_engines.append(engine)
            else:
                raise Exception(f'Engine {engine} not recognized.')
        
        # Assign built engines to member attribute
        self._engines = built_engines
        
        # Build or rebuild the inference pipeline
        self._build_inference_pipeline()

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

    def __call__(self, data, frame_idx = None, conf_min = 0.9, **kwargs):

        # Check type of passed data
        if isinstance(data,AnnotatedVideo):
            
            video_res = {}
            
            for aframe in data:
                frame = aframe.image
                frame_idx = aframe.index
                
                inf_res = self.step(frame,
                                    frame_idx)
                
                frame = inf_res['ZeroCorners']['frame']
                idx = inf_res['PreprocEngAWA']['idx']
                df_annot = inf_res['YOLO_EnDecode_Engine']
                if len(df_annot)!=0:
                    df_annot = df_annot.loc[df_annot['conf'] >= conf_min]
                
                video_res[idx] = (frame,df_annot)
            
            # Convert to AnnotatedVideo
            aframes = []
            for idx, res in video_res.items():
                aframe = AnnotatedFrame(idx,res[0],res[1])
                aframes.append(aframe)
                
            avideo = AnnotatedVideo()
            avideo.from_AnnotatedFrames(frames=aframes)
            return avideo
        
        else:
            frame = data
            return self.step(frame,
                             frame_idx,
                             **kwargs)
        
        
    # def process(self,data,**kwargs):
    #     if isinstance(data,dict):
    #         return self.step(frame = data['frame'],
    #                          idx = data['idx'],
    #                          **kwargs)
    #     elif isinstance(data,AnnotatedVideo):
    #         return self._process_avideo(data,**kwargs)
    #     else:
    #         raise NotImplementedError()

    def save(self):
        """
        Overrides standard save method, which only stores attributes, but 
        is not capable of storing objects which have a save() method of 
        their own.

        Returns
        -------
        attr_dict.

        """
        
        attr_dict = {}
        
        for attr_name in dir(self):
            # get the attribute *on the class*, not the instance
            attr = getattr(self.__class__, attr_name, None)
        
            # check if it's a property
            if isinstance(attr, property):
                
                # Derived from the engines when built, not a parameter
                if attr_name == 'engine_names':
                    continue
                
                # Retrieve the value of the property attr
                attr_val = getattr(self, attr_name)
                
                # Exeption for list of engines
                if attr_name == 'engines':
                    
                    attr_dict['engines'] = []
                    engines = attr_val
                    
                    for engine in engines:
                        attr_dict['engines'].append(engine.save())
                
                else:
                
                    # If the property has a save() method, save the return value of
                    # that method
                    if hasattr(attr_val, "save") and callable(attr_val.save):
                        attr_dict[attr_name] = attr_val.save()
                    else:
                        attr_dict[attr_name] = attr_val
                
        # Append name
        attr_dict['name'] = self.name
                
        return attr_dict

    def step(self,
             frame : np.ndarray,
             frame_idx : int, 
             **kwargs):
        
        # db output
        # print(f'Frame index {self._frame_idx}.')
        
        # If ground truth annotations are provided, these will be used for 
        # updating the background engine
        gt = kwargs.pop('gt', None)
        
        # If index is provided (e.g. because a video with indexed frames is 
        # processed) use that index, otherwise use the internal counter
        frame_idx = self._frame_idx if frame_idx is None else frame_idx
        
        # Initialize a dictionary for storing the input, intermediate results,
        # and final output of the inference pipeline
        inference = {}
        inference['input'] = {'frame':frame, 
                              'idx': frame_idx}    # the first element is the raw frame
               
        # Run all engines after each other in the order that they were given
        for engine_name,engine in self._inference_pipeline.items():
            
            # print(f'Processing engine: {engine_name}')
            # Obtain the input to the engine from self.IOmapping
            engine_input = self.IOmapping[engine_name]
            
            # Feed the input to the engine, and store the engines output under
            # its name 
            try:
                inference[engine_name] = engine(inference[engine_input])
            except Exception:
                logger.exception("Engine %s failed", engine_name)
                raise
        
        
        
        # If there is an engine that requires updating (i.e. BackgroundSub)
        # do that here
        self.update_engines(inference,gt)
        
        # for engine_name in self._engines_requiring_update:
        #     self._inference_pipeline[engine_name].update_step()
            
        # if gt_annot is not None:
        #     self._inference_pipeline[engine_name]
        
        # Increment the internal counter (whether it is used or not)
        self._frame_idx += 1
            
        return inference
    
    def update_engines(self,
                       inference : dict,
                       gt = None):
        
        bg_engine = self._inference_pipeline.get('BackgroundSub')
        if bg_engine is None:
            return

        # The background subtraction index needs updating using either the
        # detections inferred by the model or the ground truth annotations
        if gt is not None:
            update_annotations = gt
        else:
            update_annotations = inference['YOLO_EnDecode_Engine']
            
    
        update_frame = inference['ZeroCorners']['frame']
    
        bg_engine.update_bg(update_frame, update_annotations)
        
        
        
    
    def _process_avideo(self,
                        avideo : AnnotatedVideo,
                        **kwargs) -> AnnotatedVideo:
        """
        Function for processing an AnnotatedVideo.

        Parameters
        ----------
        video : AnnotatedVideo
            DESCRIPTION.
        **kwargs : TYPE
            DESCRIPTION.

        Returns
        -------
        AnnotatedVideo
            DESCRIPTION.

        """
        
        gt_update = kwargs.pop('gt_update',False)
        
        # List for storing results for each frame
        frame_results = []
        
        # Loop over whole video
        for aframe in avideo:
            
            # Get frame
            frame = aframe.image
            
            # Get annotations
            if gt_update:
                gt = aframe.annotations
            else:
                gt = None
            
            
            # Pass frame to inference pipeline via step()
            inference_result = self.step(frame,
                                         gt = gt)
            
            # The final result is the output of the last engine
            last_engine_name = list(self._inference_pipeline.keys())[-1]
            frame_result = inference_result[last_engine_name]
            
            # Build an AnnotatedFrame from the last result
            frame_results.append(frame_result)
            
        # Put the result together to an AnnotatedVideo. Some filters are acausal,
        # therefore check index of each frame, keep only the latest result
        # for every frame if multiple exist.
        avideo_dict = {}
        for result in frame_results:
            avideo_dict[result['idx']] = AnnotatedFrame(result['idx'],
                                                        result['frame'],
                                                        result.pop('annotations',None))
        
        return AnnotatedVideo(list(avideo_dict.values()))
            
            
            
            
    
    def _build_inference_pipeline(self) -> None:
        
        # The inference pipeline is just an ordered dict of engines
        self._inference_pipeline = {engine.name : engine for engine in self.engines}
        
        # Create an input/output mapping from the engines' names and their order
        self._determineIOMapping()

        # Fail here, rather than once a frame reaches the model, if the
        # preprocessing chain and the model disagree on the channel count
        self._check_input_channels()
        
        # Check which engines need updating after each step
        # engines_requiring_update = []
        # for engine_name, engine in self._inference_pipeline.items():
        #     if hasattr(engine,'update_step'):
        #         if callable(engine.update_step):
        #             engines_requiring_update.append(engine_name)
        
        # self._engines_requiring_update = engines_requiring_update
                    
        
    def _check_input_channels(self) -> None:
        """Check that the preprocessing chain emits as many channels as the
        model was built for.

        The count follows from NetInput's channels or, without NetInput, from
        BackgroundSub.stack_raw (2 channels if set), so it is known without
        running a frame through the pipeline. Also checks that BackgroundSub
        is there exactly when NetInput needs 'bgsub'. Without this check a mismatch shows up only once a frame
        reaches the model, as a per-frame exception raised inside the first
        convolution and swallowed by whatever is driving the pipeline.
        """
        bg_engine = self._inference_pipeline.get('BackgroundSub')
        net_input = self._inference_pipeline.get('NetInput')
        stack_raw = bool(getattr(bg_engine,'stack_raw',False))

        # BackgroundSub (stacked) exactly when NetInput needs 'bgsub'
        if net_input is not None:
            needs_bgsub = 'bgsub' in net_input.channels
            if needs_bgsub and not stack_raw:
                raise ValueError("NetInput channel 'bgsub' needs BackgroundSub "
                                 "with stack_raw = True.")
            if not needs_bgsub and bg_engine is not None:
                raise ValueError(f'NetInput channels {net_input.channels} do not '
                                 f'use BackgroundSub, remove it from the chain.')

        dl_engine = self._inference_pipeline.get('DLEngine')

        if dl_engine is None:
            return

        model_shape = getattr(dl_engine,'input_shape',None)

        if model_shape is None:
            return

        model_channels = model_shape[-1]

        # NetInput sets the channels itself
        if net_input is not None:
            if len(net_input.channels) != model_channels:
                raise ValueError(
                    f'Channel mismatch between preprocessing and model: '
                    f'NetInput emits {net_input.channels}, but the model was '
                    f'built for {model_channels} channel(s) (input_shape '
                    f'{tuple(model_shape)}).')
            return

        frame_channels = 2 if stack_raw else 1

        if frame_channels != model_channels:
            raise ValueError(
                'Channel mismatch between preprocessing and model: the '
                f'chain emits {frame_channels} channel(s) '
                f'(BackgroundSub.stack_raw = {stack_raw}), but the model was '
                f'built for {model_channels} (input_shape '
                f'{tuple(model_shape)}). Set stack_raw and the model '
                'input_shape consistently.')

    def _determineIOMapping(self) -> None:
        
        # Dictionary that maps engine.name -> engine input 
        IOmapping = {}
        
        # The first engine in the row always obtains the input frame
        IOmapping[self.engines[0].name] = 'input'
        
        # The subsequent engines obtain the output from the previous frame 
        # as input
        for engine_curr, engine_prev in zip(self.engines[1::],self.engines[0:-1]):
            IOmapping[engine_curr.name] = engine_prev.name
        
        # Store the mapping as attribute
        self.IOmapping = IOmapping
        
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
                


# class InferenceEngine:
#     """Wraps a trained YOLOv2Tiny model + a BackgroundModel into a single
#     stateful, frame-by-frame detector.

#     Parameters
#     ----------
#     model : YOLOv2Tiny
#         A model instance already built at some fixed input_shape.
#     anchors : array-like of (w, h) pairs
#         Same anchors the model was trained with.
#     background_model : BackgroundModel
#         A BackgroundModel instance sized for this model's input_shape
#         (i.e. background_model.htpa.h/.w must match model.input_shape[:2]).
#         Pass a fresh, not-yet-initialized instance to start a new stream;
#         pass an already-warmed-up instance to resume one.
#     num_classes, conf_threshold, nms_iou_threshold, max_detections :
#         Forwarded to decode_predictions() on every step.
#     """

#     def __init__(
#         self,
#         model,
#         anchors,
#         background_engine: BackgroundEngine,
#         num_classes: int = 1,
#         conf_threshold: float = 0.5,
#         nms_iou_threshold: float = 0.3,
#         max_detections: int = 100,
#     ):
#         self.model = model
#         self.anchors = np.asarray(anchors, dtype=np.float32)
#         self.bg_engine = background_engine
#         self.num_classes = num_classes
#         self.conf_threshold = conf_threshold
#         self.nms_iou_threshold = nms_iou_threshold
#         self.max_detections = max_detections

#         self.img_h, self.img_w, _ = model.input_shape
#         self._frame_counter = 0

#     def step(self, raw_frame: np.ndarray) -> FrameResult:
#         """Process ONE new raw (uint16) frame:
#           1. Background-subtract it (if the background isn't established
#              yet, no detection is possible this step -- see below).
#           2. Run the model and decode its output into pixel-space boxes.
#           3. Update the background using THIS step's own detections
#              (not ground truth -- see module docstring).

#         Returns a FrameResult with whatever detections were found (empty
#         if the background wasn't established yet).
#         """
#         idx = self._frame_counter
#         self._frame_counter += 1

#         subtracted = self.bg_engine.subtract(raw_frame)

#         if subtracted is None:
#             # Background not established yet (per N_init). No detection is
#             # possible this step -- but we still call update_bg() so the
#             # background keeps progressing toward being established. No
#             # detections exist yet to exclude by, so pass an empty list.
#             self.bg_engine.update_bg(raw_frame, [])
#             return FrameResult(index=idx, detections=[], background_established=False)

#         net_input = subtracted[np.newaxis, :, :, np.newaxis].astype(np.float32)
#         y_pred = self.model(net_input, training=False)[0]  # drop batch dim

#         detections = decode_predictions(
#             y_pred, self.anchors, self.img_h, self.img_w,
#             num_classes=self.num_classes,
#             conf_threshold=self.conf_threshold,
#             nms_iou_threshold=self.nms_iou_threshold,
#             max_detections=self.max_detections,
#         )

#         # Update background using the model's OWN detections (inference-time
#         # convention -- see module docstring).
#         boxes_for_update = [(d.xtl, d.ytl, d.xbr, d.ybr) for d in detections]
#         self.bg_engine.update_bg(raw_frame, boxes_for_update)

#         return FrameResult(index=idx, detections=detections, background_established=True)
    
#     def process(self,data,**kwargs):
#         if isinstance(data,dict):
#             return self._process_frame(frame = data['frame'],
#                                        idx = data['idx'],
#                                        **kwargs)
#         elif isinstance(data,AnnotatedVideo):
#             return self._process_avideo(data,**kwargs)
#         else:
#             raise NotImplementedError()

#     def _process_frame(self,
#                        frame:np.ndarray,
#                        idx:int,
#                        **kwargs:dict) -> dict:
        
#         # Get keyword arguments
#         gt_annot = kwargs.pop('gt_annot',None)
        
#         update_bg = kwargs.pop('update_bg',False)
#         use_gt = kwargs.pop('use_gt',True)
        
#         # Subtract background from frame (returns background-subtracted frame
#         # or None, if background has not yet been established)
#         bg_sub = self.bg_engine.subtract(frame)
        
#         if bg_sub is None:
#             # If background is not established yet, just update the background
#             # using the current frame and return 
#             self.bg_engine.update_bg(frame, [])
#             return AnnotatedFrame(index=idx,
#                                   annotations=None,
#                                   image = frame,
#                                   metadata = {'background_established':False})
        
#         # If background has been established, convert input frame to proper shape
#         net_input = bg_sub[np.newaxis, :, :, np.newaxis].astype(np.float32)
        
#         # Evaluate network on the input frame
#         y_pred = self.model(net_input, training=False)[0]   # drop batch dim
        
#         # Decode the raw network outputs
#         detections = decode_predictions(
#             y_pred, self.anchors, self.img_h, self.img_w,
#             num_classes=self.num_classes,
#             conf_threshold=self.conf_threshold,
#             nms_iou_threshold=self.nms_iou_threshold,
#             max_detections=self.max_detections,
#         )
        
#         # Convert detections to pd.DataFrame   
#         bboxes = [(d.xtl, d.ytl, d.xbr, d.ybr, d.class_id, d.conf) for d in detections]

#         annot_index = pd.Index(data = range(len(bboxes)),
#                                name = 'id')
#         columns = ['xtl', 'ytl', 'xbr', 'ybr', 'label', 'score']
        
#         annot_df = pd.DataFrame(index = annot_index,
#                                 data = bboxes,
#                                 columns = columns)
        
#         # Update background     
#         self.bg_engine.update_bg(frame,
#                                  annot_df)
        
#         # Return the result
#         return AnnotatedFrame(index=idx,
#                               annotations=annot_df,
#                               image = bg_sub,
#                               metadata = {'background_established':True})
          
#     def _process_avideo(self,
#                         video:AnnotatedVideo,
#                         **kwargs):
        
#         # Check if inputs have proper type
#         if not isinstance(video,AnnotatedVideo):
#             raise TypeError('video is not type AnnotatedVideo')
                     
#         # Initialize list to store video with detection results in
#         annotated_frames = []

#         for frame in video:
            
#             # Get frame, annotations and index
#             img = frame.image
#             img = img.astype(np.uint16)

#             idx = frame.index
            
#             annotations = frame.annotations
#             bboxes = [(a.xtl, a.ytl, a.xbr, a.ybr) for _,a in annotations.iterrows()]
            
#             # Call process_frame() on frame
#             annot_frame = \
#                 self._process_frame(img,
#                                     idx,
#                                     gt_annot = annotations,
#                                     **kwargs)
            
#             # Append returned AnnotatedFrame 
#             annotated_frames.append(annot_frame)
                       
#         # In the end return an annotated video
#         return AnnotatedVideo(frames = annotated_frames)
        
#     def process_video(self, video) -> List[FrameResult]:
#         """Run .step() over every frame of an AnnotatedVideo, IN ORDER
#         (background state is sequential/stateful, so order matters --
#         same constraint as BackgroundModel itself, discussed earlier for
#         why sequences must be processed independently and in temporal
#         order rather than shuffled).

#         Ground-truth annotations on `video`'s frames are NOT used here
#         (this only produces detections, mirroring true inference-time
#         behavior with no access to ground truth) -- pair the returned
#         FrameResults with frame.annotations yourself if you want to
#         compute detection accuracy metrics.
#         """
#         results = []
#         for frame in video.frames:           
#             result = self.step(frame.image.astype(np.uint16))
#             results.append(result)
#         return results


# See test_inference.py for a runnable self-test -- it can't live in this
# file's own __main__ block, since the module-level `from background
# import BackgroundModel` above must succeed before any test-only mocking
# of hspy/hsod could run (same constraint background.py itself has).
