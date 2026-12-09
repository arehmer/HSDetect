# -*- coding: utf-8 -*-
"""
Created on Tue Nov 21 11:30:01 2023

@author: rehmer
"""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from hsdetect.cv.detectors import Detector,build_detector
from hsdetect.cv.trackers import Tracker,build_tracker
from hsdetect.cv.proposal_engines import BackSub
from . import boxes

from hsdetect import Engine

# Marker identifying this .py as a module containing engines
IS_ENGINE_MODULE = True

def build_tracktor(**kwargs):
    name = kwargs.pop('name')
    if name == 'HSv01':
        return HSv01(**kwargs)

import ast       
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

class Tracktor(Engine):
    
    def __init__(self,
                 SensorType:int,
                 **attr_dict:dict):
        
        self.SensorType = SensorType  

    @property
    def SensorType(self):
        return self._SensorType
    
    @SensorType.setter
    def SensorType(self,SensorType:int):
        self._SensorType = SensorType
        
        
           

    def process(self,data,**kwargs):
        if isinstance(data,dict):
            return self._process_frame(frame = data['frame'],
                                       idx = data['idx'],
                                       **kwargs)
        else:
            raise NotImplementedError()
            
            
    def _process_frame(self,
                        frame:np.ndarray,
                        idx:int,
                        **kwargs:dict) -> dict:
        
        # Get keyword arguments
        gt_annot = kwargs.pop('gt_annot',None)
        update_bg = kwargs.pop('update_bg',True)
        use_gt = kwargs.pop('use_gt',False)
        
        frame = frame.astype(np.uint16)

        det, frame_pre = self.track(frame, idx)
        det.index.rename('id',inplace=True)

        return_dict = {'frame_pre':frame_pre,
                       'idx_pre':None,
                       'detections': det}

        # Add background to return dict if BackSub is applied
        proposal_engine = self.detector.proposal_engine
        if isinstance(proposal_engine, BackSub):
            return_dict['bg'] = proposal_engine._bg
            return_dict['bg_mask'] = proposal_engine._bg_mask
                
        # If the ProposalEngine uses background subtraction, update the 
        # background
        if isinstance(proposal_engine, BackSub):
            if update_bg:
                # Use the given annotations background updating
                if use_gt:
                    detections = gt_annot
                # Use the predictions for background updating
                else:
                    detections = return_dict['detections']
                    
                proposal_engine.update_bg(return_dict['frame_pre'],
                                          detections)
        
        return return_dict 
            
        
      
    def save(self):
        """
        Overrides standard save method, which only stores attributes, but 
        is not capable of storing objects which have a save() method of 
        their own.

        Returns
        -------
        None.

        """
        
        attr_dict = {}
        
        for attr_name in dir(self):
            # get the attribute *on the class*, not the instance
            attr = getattr(self.__class__, attr_name, None)
        
            # check if it's a property
            if isinstance(attr, property):
                
                # Retrieve the value of the property attr
                attr_val = getattr(self, attr_name)
                
                # If the property has a save() method, save the return value of
                # that method
                if hasattr(attr_val, "save") and callable(attr_val.save):
                    attr_dict[attr_name] = attr_val.save()
                else:
                    attr_dict[attr_name] = attr_val
                
        # Append name
        attr_dict['name'] = self.name
                
        return attr_dict        

        

class HSv01(Tracktor):
    
    name = 'HSv01'
    
    def __init__(self,**attr_dict):
        
        super(HSv01,self).__init__(attr_dict['SensorType'])
        
        self.detector = attr_dict.pop('detector',None)
        self.tracker = attr_dict.pop('tracker',None)
        self.s_active = attr_dict.pop('s_active',0)                             # minimal score an active track needs to have to not get a strike
        self.s_init = attr_dict.pop('s_init',0.5)                               # minimal score a detection needs to have to initialize a track
        self.N_init = attr_dict.pop('N_init',3)
        self.IoU_active = attr_dict.pop('IoU_active',0.7)                       # minimal IoU between a new detection and an active track to be considered corresponding
        self.IoU_init = attr_dict.pop('IoU_init',0.1)                           # maximal IoU between a new detection and any active track for the detection to consitute a new track
        self.IoU_redundant = attr_dict.pop('IoU_redundant',0.85)                # maximal IoU allowed between two tracks before they are determined to be tracking the same object   
        self.strikes_lim = attr_dict.pop('strikes_lim',30)                      # maximal number of strikes (detections below score_lim_active) in a row before track is deleted
        self.score_lim_del = attr_dict.pop('score_lim_del',-1.5)                # If any track gets a score below this value, it is instantly deleted whatever the number of strikes
        self.alpha = attr_dict.pop('alpha',2)                                   #  Weight for pixels in blocks in qmodel that are outside the mask from 0, ..., 10

        if not self.s_active <= self.s_init:
            raise ValueError('s_active needs to be equal or less than s_init!')
        if not self.score_lim_del <= self.s_active:
            raise ValueError('score_lim_del needs to be equal or less than s_active!')

        self.reset()
        
    def reset(self):
        """Removes all tracks."""
        self._tracks = []           # list of dicts with the columns of boxes.TRACK_COLUMNS
        self._trackers = {}         # track id -> Tracker
        self._rng = random.Random()

    def track(self, frame:np.ndarray, idx:int) -> tuple[pd.DataFrame, np.ndarray]:
        """
        One step of the tracktor:

        1. Preprocess the frame.
        2. Move every track with its tracker, drop tracks smaller than 2x2.
        3. Score the tracks with the classifier. A tentative track becomes
           confirmed after N_init scores >= s_init and is dropped at a lower
           score. A confirmed track gets a strike for a score < s_active and
           is dropped after strikes_lim strikes or a score < score_lim_del.
           Of two tracks enclosing each other or overlapping with
           IoU >= IoU_redundant the smaller or lower scored one is dropped.
        4. Detect. A detection with IoU >= IoU_active to a track and a higher
           score replaces it, a detection with IoU < IoU_init to all tracks
           and score > s_init starts a new tentative track.

        Returns the tracks and the preprocessed frame.
        """
        pre = self.detector.preproc_engine.process({'frame': frame, 'idx': idx})
        frame_pre, idx_pre = pre['frame'], pre['idx']

        self._apply_trackers(frame_pre)
        self._tracks = [t for t in self._tracks if t['w'] >= 2 and t['h'] >= 2]
        self._score_tracks(frame_pre)
        self._treat_tentative_tracks()
        self._treat_active_tracks()
        self._delete_redundant_tracks()

        detections = boxes.to_track_frame(self.detector.detect(frame_pre, idx_pre))
        init_tracks, tp_tracks = self._assign_detections_to_tracks(
            detections.to_dict('records'))
        for track in init_tracks:
            track_id = self._unique_track_id()
            track['track'] = track_id
            track['idx'] = track_id
            track['pos_detections'] = 1
            self._add_track(frame_pre, track)
        for track in tp_tracks:
            self._tracks = [t for t in self._tracks if t['track'] != track['track']]
            self._add_track(frame_pre, track)

        for track in self._tracks:
            track['image_id'] = idx_pre
        self._trackers = {t['track']: self._trackers[t['track']] for t in self._tracks}

        return boxes.to_track_frame(pd.DataFrame(self._tracks)), frame_pre

    def _add_track(self, frame:np.ndarray, track:dict):
        tracker = copy.deepcopy(self.tracker)
        tracker.init_target(frame, (track['xtl'], track['ytl'], track['w'], track['h']))
        self._tracks.append(track)
        self._trackers[track['track']] = tracker

    def _apply_trackers(self, frame:np.ndarray):
        for track in self._tracks:
            box = (track['xtl'], track['ytl'], track['xbr'], track['ybr'])
            xtl, ytl, xbr, ybr = self._trackers[track['track']].track_box(frame, box)
            track.update(xtl=xtl, ytl=ytl, xbr=xbr, ybr=ybr,
                         w=xbr - xtl, h=ybr - ytl)

    def _score_tracks(self, frame:np.ndarray):
        if len(self._tracks) == 0:
            return
        tracks = boxes.to_detect_frame(pd.DataFrame(self._tracks))
        mask = np.ones(frame.shape, np.uint8)
        scored = self.detector.SubDetector.process_rois(frame, mask, tracks)
        for track, score in zip(self._tracks, scored['score']):
            track['score'] = float(score)

    def _treat_tentative_tracks(self):
        kept = []
        for track in self._tracks:
            if not track['confirmed']:
                track['label'] = 1
                if track['score'] < self.s_init:
                    continue
                track['pos_detections'] += 1
                if track['pos_detections'] >= self.N_init:
                    track['confirmed'] = True
            kept.append(track)
        self._tracks = kept

    def _treat_active_tracks(self):
        kept = []
        for track in self._tracks:
            if track['confirmed']:
                track['label'] = 1
                if track['score'] < self.score_lim_del:
                    continue
                if track['score'] < self.s_active:
                    track['strikes'] += 1
                if track['strikes'] >= self.strikes_lim:
                    continue
                if track['score'] >= self.s_active:
                    track['strikes'] = 0
            kept.append(track)
        self._tracks = kept

    def _delete_redundant_tracks(self):
        n = len(self._tracks)
        if n < 2:
            return
        b = np.array([[t['xtl'], t['ytl'], t['xbr'], t['ybr']] for t in self._tracks])
        iou = boxes.box_IoU(b, b)
        delete = [False] * n
        for i in range(n):
            if delete[i]:
                continue
            for j in range(i + 1, n):
                if delete[j]:
                    continue
                i_encloses_j = np.all(b[j, :2] >= b[i, :2]) and np.all(b[j, 2:] <= b[i, 2:])
                j_encloses_i = np.all(b[i, :2] >= b[j, :2]) and np.all(b[i, 2:] <= b[j, 2:])
                if i_encloses_j:
                    delete[j] = True
                    continue
                if j_encloses_i:
                    delete[i] = True
                    break
                if iou[i, j] >= np.float32(self.IoU_redundant):
                    if self._tracks[i]['score'] < self._tracks[j]['score']:
                        delete[i] = True
                        break
                    delete[j] = True
        self._tracks = [t for t, d in zip(self._tracks, delete) if not d]

    def _assign_detections_to_tracks(self, detections:list) -> tuple[list, list]:
        """Detections that start new tracks and detections that replace
        existing tracks."""
        if self._tracks and detections:
            b_det = np.array([[d['xtl'], d['ytl'], d['xbr'], d['ybr']] for d in detections])
            b_trk = np.array([[t['xtl'], t['ytl'], t['xbr'], t['ybr']] for t in self._tracks])
            iou = boxes.box_IoU(b_det, b_trk)
            for det, row in zip(detections, iou):
                k = int(np.argmax(row))
                if row[k] > 0:
                    track = self._tracks[k]
                    det.update(IoU_max=float(row[k]), IoU_idxmax=k,
                               idx=track['idx'], track=track['track'],
                               confirmed=track['confirmed'], label=track['label'])

        init_tracks, tp_tracks = [], []
        for det in detections:
            if det['score'] < self.s_active:
                continue
            if (det['IoU_max'] >= np.float32(self.IoU_active)
                    and det['score'] > self._tracks[det['IoU_idxmax']]['score']):
                tp_tracks.append(det)
            if det['IoU_max'] < np.float32(self.IoU_init) and det['score'] > self.s_init:
                init_tracks.append(det)
        return init_tracks, tp_tracks

    def _unique_track_id(self) -> int:
        used = {t['track'] for t in self._tracks}
        while True:
            track_id = self._rng.randint(1, 100)
            if track_id not in used:
                return track_id

    @property
    def detector(self):
        return self._detector
    @detector.setter
    def detector(self,detector):
        if detector is None:
            self._preproc_engine = None
        elif isinstance(detector, dict):
            self._detector = build_detector(**detector)
        elif isinstance(detector,Detector):
            self._detector = detector
        else:
            Exception('Detector not recognized.')
    
    @property
    def tracker(self):
        return self._tracker
    @tracker.setter
    def tracker(self,tracker):
        if tracker is None:
            self._tracker = None
        elif isinstance(tracker, dict):
            self._tracker = build_tracker(**tracker)
        elif isinstance(tracker,Tracker):
            self._tracker = tracker
        else:
            Exception('Detector not recognized.')
    
    @property
    def s_active(self):
        return self._s_active
    @s_active.setter
    def s_active(self,s_active):
        self._s_active = s_active
        
    @property
    def s_init(self):
        return self._s_init
    @s_init.setter
    def s_init(self,s_init):
        self._s_init = s_init
        
    @property
    def N_init(self):
        return self._N_init
    @N_init.setter
    def N_init(self,N_init:int):
        self._N_init = N_init

    @property
    def IoU_active(self):
        return self._IoU_active
    @IoU_active.setter
    def IoU_active(self,IoU_active):
        self._IoU_active = IoU_active
        
    @property
    def IoU_init(self):
        return self._IoU_init
    @IoU_init.setter
    def IoU_init(self,IoU_init):
        self._IoU_init = IoU_init
        
    @property
    def IoU_redundant(self):
        return self._IoU_redundant
    @IoU_redundant.setter
    def IoU_redundant(self,IoU_redundant):
        self._IoU_redundant = IoU_redundant
    
    @property
    def strikes_lim(self):
        return self._strikes_lim
    @strikes_lim.setter
    def strikes_lim(self,strikes_lim):
        self._strikes_lim = strikes_lim
        
    @property
    def score_lim_del(self):
        return self._score_lim_del
    @score_lim_del.setter
    def score_lim_del(self,score_lim_del):
        self._score_lim_del = score_lim_del
    
    @property
    def alpha(self):
        return self._alpha
    @alpha.setter
    def alpha(self,alpha):
        self._alpha = alpha

    def save_json(self,path:Path):
        """
        Saves the dictionary containing all the attributes of the Tracktor as a
        JSON file.

        Parameters
        ----------
        path : Path
            Absolute path including file-name of the JSON file.

        Returns
        -------
        None.

        """
        
        attr_dict = self.save()
        
        with open(path, 'w') as fp:
            json.dump(attr_dict, fp)
            
        return None
