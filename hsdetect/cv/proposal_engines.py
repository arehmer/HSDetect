# -*- coding: utf-8 -*-
"""
Created on Fri May 24 10:11:20 2024

@author: rehmer
"""

import numpy as np
import pandas as pd

from hspy.tparray import TPArray
from hsdetect.cv import boxes
import cv2

from hsdetect import Engine

# Marker identifying this .py as a module containing engines
IS_ENGINE_MODULE = True

def build_proposal_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'ProposalEngineEnsemble':
        return ProposalEngineEnsemble(**kwargs)
    elif name == 'PropGenDiffplusDOG':
        return PropGenDiffplusDOG(**kwargs)
    elif name == 'BackSub':
        return BackSub(**kwargs)
    else:
        raise Exception('Proposal Generator ' + name + ' not known!')

import ast       
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]


class ProposalEngine(Engine):

    def __init__(self,SensorType:int,**attr_dict):
        
        self.SensorType = SensorType
        
        self.n_padding = attr_dict.pop('n_padding',0)
        self.filter_size = attr_dict.pop('filter_size',False)
        self.min_size = attr_dict.pop('min_size',(0,0))
        self.max_size = attr_dict.pop('max_size',(160,120))
        
        # Default mask
        htpa = TPArray(SensorType = SensorType)
        mask = 255*np.ones(htpa._npsize,
                       np.uint8)
        
        self.mask = attr_dict.pop('mask',mask)
        
                
    @property
    def SensorType(self):
        return self._SensorType
    
    @SensorType.setter
    def SensorType(self,SensorType:int):
        self._SensorType = SensorType
        
    @property
    def n_padding(self):
        return self._n_padding
    
    @n_padding.setter
    def n_padding(self,n_padding:int):
        self._n_padding = n_padding

    @property
    def filter_size(self):
        return self._filter_size
    
    @filter_size.setter
    def filter_size(self,filter_size:bool):
        self._filter_size = filter_size
        
    @property
    def min_size(self):
        return self._min_size
    
    @min_size.setter
    def min_size(self,min_size:tuple):
        self._min_size = min_size
        
    @property
    def max_size(self):
        return self._max_size
    
    @max_size.setter
    def max_size(self,max_size:tuple):
        self._max_size = max_size
        
    @property
    def mask(self):
        return self._mask
    
    @mask.setter
    def mask(self,mask:np.ndarray):
        self._mask = mask
        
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
        
        frame = frame.astype(np.uint16)

        prop = self.propose(frame, idx)
        prop.index.rename('id',inplace=True)

        return_dict = {'frame':frame,
                       'idx_pre':None,
                       'detections': prop}

        if isinstance(self, BackSub):
            return_dict['bg'] = self._bg
            return_dict['bg_mask'] = self._bg_mask
            return_dict['bg_diff'] = self._bg_diff

        return return_dict

    def propose(self, frame: np.ndarray, idx: int) -> pd.DataFrame:
        """Proposals for one uint16 frame as detection DataFrame."""
        raise NotImplementedError()

    def has_bbox_regression(self):
        return False

    def save(self):
        '''
        Returns all non-private an non-builtin attributes of this class
        as a dictionary with the purpose of reloading this instance from the
        attribute dictionary. 

        Returns
        -------
        None.

        '''
        
        attr_dict = {}
        
        for name in dir(self):
            # get the attribute *on the class*, not the instance
            attr = getattr(self.__class__, name, None)
        
            # check if it's a property
            if isinstance(attr, property):
                # read the property's value from the instance
                attr_dict[name] = getattr(self, name)
                
        # Append name
        attr_dict['name'] = self.name
        
        
        return attr_dict
    
    def reset(self):
        """Resets the internal state, e.g. the previous frame."""
        pass

class ProposalEngineEnsemble(ProposalEngine):
    
    name = 'ProposalEngineEnsemble'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        SensorType = attr_dict.pop('SensorType',None)
        super(ProposalEngineEnsemble, self).__init__(SensorType,
                                                     **attr_dict)
        
        self.engine1 = attr_dict.pop('engine1',None)
        self.engine2 = attr_dict.pop('engine2',None)
        self.engine3 = attr_dict.pop('engine3',None)
        self.engine4 = attr_dict.pop('engine4',None)
        self.engine5 = attr_dict.pop('engine5',None)

    @property
    def engine1(self):
        return self._engine1
    @engine1.setter
    def engine1(self,engine):
        self._engine1 = self._init_engine(engine)

    @property
    def engine2(self):
        return self._engine2
    @engine2.setter
    def engine2(self,engine):
        self._engine2 = self._init_engine(engine)
        
    @property
    def engine3(self):
        return self._engine3
    @engine3.setter
    def engine3(self,engine):
        self._engine3 = self._init_engine(engine)
        
    @property
    def engine4(self):
        return self._engine4
    @engine4.setter
    def engine4(self,engine):
        self._engine4 = self._init_engine(engine)
        
    @property
    def engine5(self):
        return self._engine5
    @engine5.setter
    def engine5(self,engine):
        self._engine5 = self._init_engine(engine)
    
    
    def engines(self) -> list:
        return [eng for eng in (self.engine1, self.engine2, self.engine3,
                                self.engine4, self.engine5) if eng is not None]

    def propose(self, frame: np.ndarray, idx: int) -> pd.DataFrame:
        """Proposals of all engines, concatenated."""
        props = [eng.propose(frame, idx) for eng in self.engines()]
        props = boxes.to_detect_frame(pd.concat(props) if props else None)
        props['idx'] = np.arange(len(props))
        return props

    def has_bbox_regression(self):
        return any(eng.has_bbox_regression() for eng in self.engines())

    def reset(self):
        for eng in self.engines():
            eng.reset()

    def _init_engine(self,engine):
        
        if engine is None:
            return None
        elif isinstance(engine, dict):
            return build_proposal_engine(**engine)
        elif isinstance(engine,ProposalEngine):
            return engine
        else:
            raise Exception('Proposal Generator not recognized.')
        
    def get_engine_proposals(self,**kwargs)->dict:
        '''
        Applies every proposal engine in the ensemble individually to a given
        single frame passed as np.ndarray or a video passed as pd.DataFrame
        
        Parameters
        ----------
        img : np.ndarray
            Frame to apply proposal generator to.
        img_idx : int
            Index of that frame.
        video: pd.DataFrame
            Video or sequence of frames as pd.DataFrame to apply proposal
            generator to

        Returns
        -------
        dict : TYPE
            DESCRIPTION.

        '''
        
        # Create a list with all engines
        engines = [self.engine1,
                   self.engine2,
                   self.engine3,
                   self.engine4,
                   self.engine5]
        
        # Create a dictionary to store individual results
        engine_proposals = {}
               
        for eng,e in zip(engines,range(len(engines))):
            
            if eng is not None:
                
                engine_proposals[e] = eng.process(**kwargs)
                
            else:
                
                engine_proposals[e] = None               
                
        return engine_proposals

    
    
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

          
class ProposalEngineBBoxRegression(ProposalEngine):
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        SensorType = attr_dict.pop('SensorType',None)
        super(ProposalEngineBBoxRegression, self).__init__(SensorType,
                                                           **attr_dict)
        
        # Initialize class member variables
        self.bbox_coef = \
            attr_dict.pop('bbox_coef',np.zeros((16,),np.float32)).flatten()
        self.bbox_inter = \
            attr_dict.pop('bbox_inter',np.zeros((4,),np.float32)).flatten()

    @property
    def bbox_coef(self):
        return self._bbox_coef
    @bbox_coef.setter
    def bbox_coef(self,bbox_coef:int):
        self._bbox_coef = bbox_coef

    @property
    def bbox_inter(self):
        return self._bbox_inter
    @bbox_inter.setter
    def bbox_inter(self,bbox_inter:int):
        self._bbox_inter = bbox_inter
        
    def has_bbox_regression(self):
        return bool(np.any(self.bbox_coef != 0) or np.any(self.bbox_inter != 0))

    def filter_by_size(self, proposals: pd.DataFrame) -> pd.DataFrame:
        """Keeps proposals within min_size and max_size if filter_size is set."""
        if self.filter_size:
            w_ok = proposals['w'].between(self.min_size[0], self.max_size[0])
            h_ok = proposals['h'].between(self.min_size[1], self.max_size[1])
            proposals = proposals.loc[w_ok & h_ok].reset_index(drop=True)
        return proposals

    def finalize_proposals(self, proposals: pd.DataFrame) -> pd.DataFrame:
        """Size filter, bounding box regression and padding of proposals."""
        proposals = self.filter_by_size(proposals)
        if self.has_bbox_regression():
            proposals = self.apply_regression_model(proposals)
        if self.n_padding != 0:
            proposals = self.pad_bboxes(proposals)
        return proposals

    def apply_regression_model(self, proposals: pd.DataFrame) -> pd.DataFrame:
        """Moves each box corner by an offset relative to the box size that
        is linear in the corner coordinates. Boxes that collapse are dropped."""
        if len(proposals) == 0:
            return proposals
        tparray = TPArray(SensorType=self.SensorType)
        coef = np.asarray(self.bbox_coef, np.float32).reshape(4, 4)
        inter = np.asarray(self.bbox_inter, np.float32).reshape(4)
        corners = proposals[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.float32)
        size = (corners[:, 2:] - corners[:, :2])
        offset = corners @ coef.T + inter
        pred = offset * np.tile(size, 2) + corners
        pred = np.sign(pred) * np.floor(np.abs(pred) + 0.5)
        limit = np.array([tparray.width, tparray.height] * 2)
        pred = np.clip(pred, 0, limit).astype(np.int64)
        proposals = proposals.copy()
        proposals[['xtl', 'ytl', 'xbr', 'ybr']] = pred
        proposals['w'] = proposals['xbr'] - proposals['xtl']
        proposals['h'] = proposals['ybr'] - proposals['ytl']
        keep = (proposals['w'] > 0) & (proposals['h'] > 0)
        return proposals.loc[keep].reset_index(drop=True)

    def pad_bboxes(self, proposals: pd.DataFrame) -> pd.DataFrame:
        tparray = TPArray(SensorType=self.SensorType)
        n = self.n_padding
        proposals = proposals.copy()
        proposals['xtl'] = (proposals['xtl'] - n).clip(lower=0)
        proposals['ytl'] = (proposals['ytl'] - n).clip(lower=0)
        proposals['xbr'] = (proposals['xbr'] + n).clip(upper=tparray.width)
        proposals['ybr'] = (proposals['ybr'] + n).clip(upper=tparray.height)
        proposals['w'] = proposals['xbr'] - proposals['xtl']
        proposals['h'] = proposals['ybr'] - proposals['ytl']
        return proposals

        

class PropGenDiffplusDOG(ProposalEngineBBoxRegression):
    
    name = 'PropGenDiffplusDOG'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        super(PropGenDiffplusDOG, self).__init__(**attr_dict)
        
        # Initialize class member variables
        self.movement_thresh = attr_dict.pop('movement_thresh',2)
        self.connectivity = attr_dict.pop('connectivity',4)
        self.area_thresh = attr_dict.pop('area_thresh',3)
        self.sigma1 = attr_dict.pop('sigma1',1.1)
        self.sigma2 = attr_dict.pop('sigma2',0)
        self.kernel_size = attr_dict.pop('kernel_size',3)
        self.dog_thresh = attr_dict.pop('dog_thresh',3)
        self.dog_region = attr_dict.pop('dog_region',3)
        self.intensity_weight = attr_dict.pop('intensity_weight',3)

        self.reset()

    def reset(self):
        self._prev_frame = np.zeros(self.mask.shape, np.uint16)

    def propose(self, frame: np.ndarray, idx: int) -> pd.DataFrame:
        """
        Boxes of moving regions (difference to the previous frame) and boxes
        of warm blobs (difference of Gaussians) around them, each extended by
        the enclosing boxes of their hierarchical clustering.
        """
        moving = self.filter_by_size(self._to_frame(self._movement_boxes(frame), idx))
        blobs = self.filter_by_size(self._to_frame(self._dog_boxes(frame, moving), idx))
        proposals = boxes.to_detect_frame(pd.concat([moving, blobs]))
        proposals['idx'] = np.arange(len(proposals))
        return self.finalize_proposals(proposals)

    @staticmethod
    def _to_frame(corners: np.ndarray, idx: int) -> pd.DataFrame:
        return boxes.to_detect_frame(pd.DataFrame({
            'idx': np.arange(len(corners)),
            'xtl': corners[:, 0], 'ytl': corners[:, 1],
            'xbr': corners[:, 2], 'ybr': corners[:, 3],
            'w': corners[:, 2] - corners[:, 0], 'h': corners[:, 3] - corners[:, 1],
            'image_id': idx}))

    def _movement_boxes(self, frame: np.ndarray) -> np.ndarray:
        """Clustered boxes of the connected components with at least
        area_thresh pixels where |frame - previous frame| > movement_thresh
        inside the mask."""
        moving = (cv2.absdiff(frame, self._prev_frame) > self.movement_thresh) & (self.mask > 0)
        self._prev_frame = frame.copy()
        _, _, stats, _ = cv2.connectedComponentsWithStats(moving.astype(np.uint8),
                                                          connectivity=self.connectivity)
        stats = stats[1:]
        stats = stats[stats[:, cv2.CC_STAT_AREA] >= self.area_thresh]
        corners = np.column_stack([stats[:, 0], stats[:, 1],
                                   stats[:, 0] + stats[:, 2], stats[:, 1] + stats[:, 3]])
        return boxes.cluster_boxes(corners)

    def _dog_boxes(self, frame: np.ndarray, rois: pd.DataFrame) -> np.ndarray:
        """Clustered bounding boxes of the outer contours where the difference
        of Gaussians exceeds dog_thresh, searched in every RoI enlarged by
        dog_region."""
        if len(rois) == 0:
            return np.zeros((0, 4), np.int64)
        h, w = frame.shape
        ksize = (self.kernel_size, self.kernel_size)
        heavy = cv2.GaussianBlur(frame, ksize, self.sigma1)
        less = cv2.GaussianBlur(frame, ksize, self.sigma2) if self.sigma2 != 0 else frame
        binary = np.where(cv2.subtract(less, heavy) > self.dog_thresh, 255, 0).astype(np.uint8)

        r = self.dog_region
        out = []
        for xtl, ytl, xbr, ybr in rois[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy():
            x0, y0 = max(0, xtl - r), max(0, ytl - r)
            x1, y1 = min(w, xbr + r), min(h, ybr + r)
            contours, _ = cv2.findContours(np.ascontiguousarray(binary[y0:y1, x0:x1]),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rects = np.array([cv2.boundingRect(c) for c in contours], np.int64).reshape(-1, 4)
            corners = np.column_stack([rects[:, 0] + x0, rects[:, 1] + y0,
                                       rects[:, 0] + rects[:, 2] + x0,
                                       rects[:, 1] + rects[:, 3] + y0])
            out.append(boxes.cluster_boxes(corners))
        return np.concatenate(out)

    @property
    def movement_thresh(self):
        return self._movement_thresh
    
    @movement_thresh.setter
    def movement_thresh(self,thresh:int):
        self._movement_thresh = thresh

    @property
    def connectivity(self):
        return self._connectivity
    
    @connectivity.setter
    def connectivity(self,connectivity:int):
        self._connectivity = connectivity
        
    @property
    def area_thresh(self):
        return self._area_thresh
    
    @area_thresh.setter
    def area_thresh(self,area_thresh:int):
        self._area_thresh = area_thresh
    
    @property
    def sigma1(self):
        return self._sigma1
    @sigma1.setter
    def sigma1(self,sigma1:float):
        self._sigma1 = sigma1

    @property
    def sigma2(self):
        return self._sigma2
    @sigma2.setter
    def sigma2(self,sigma2:float):
        self._sigma2 = sigma2
        
    @property
    def kernel_size(self):
        return self._kernel_size
    @kernel_size.setter
    def kernel_size(self,kernel_size:int):
        self._kernel_size = kernel_size    
    
    @property
    def dog_thresh(self):
        return self._dog_thresh
    @dog_thresh.setter
    def dog_thresh(self,dog_thresh:int):
        self._dog_thresh = dog_thresh
        
    @property
    def dog_region(self):
        return self._dog_region
    @dog_region.setter
    def dog_region(self,dog_region:int):
        self._dog_region = dog_region
        
class BackSub(ProposalEngineBBoxRegression):
    
    name = 'BackSub'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        super(BackSub, self).__init__(**attr_dict)
        
        # Initialize class member variables
        self.diff_thresh = attr_dict.pop('diff_thresh',30)
        self.bg_update_thresh = attr_dict.pop('bg_update_thresh',8)
        self.decay = attr_dict.pop('decay',0.99)
        self.N_init = attr_dict.pop('N_init',5)


        self.reset()

    # Detections are enlarged by this many pixels before they are excluded
    # from the background update
    pix_enlarge = 2

    def reset(self):
        self._bg = None
        self._bg_mask = None
        self._bg_diff = None
        self._bg_valid = False
        self._n_init = 0

    @property
    def diff_thresh(self):
        return self._diff_thresh
    
    @diff_thresh.setter
    def diff_thresh(self,diff_thresh:int):
        self._diff_thresh = diff_thresh

    @property
    def bg_update_thresh(self):
        return self._bg_update_thresh
    
    @bg_update_thresh.setter
    def bg_update_thresh(self,bg_update_thresh:int):
        self._bg_update_thresh = bg_update_thresh

    @property
    def decay(self):
        return self._decay
    
    @decay.setter
    def decay(self,decay:float):
        self._decay = decay
        
    @property
    def N_init(self):
        return self._N_init
    
    @N_init.setter
    def N_init(self,N_init:int):
        self._N_init = N_init
        
    def set_initial_bg(self, bg : np.ndarray , bg_mask : np.ndarray):
        """
        

        Parameters
        ----------
        bg : np.ndarray
            DESCRIPTION.
        bg_mask : np.ndarray
            DESCRIPTION.

        Returns
        -------
        None.

        """
        
        # Type checks 
        if not isinstance(bg,np.ndarray) or not (bg.dtype == np.uint16):
            raise TypeError(f'bg is type {bg.dtype} instead of {np.uint16}')

        if not isinstance(bg_mask,np.ndarray) or not (bg_mask.dtype == np.uint8):
            raise TypeError(f'bg_mask is type {bg_mask.dtype} instead of {np.uint8}')
            
        self._bg = bg.copy()
        self._bg_mask = bg_mask.copy()
        self._bg_valid = True

    def update_bg(self, frame : np.ndarray , detections : pd.DataFrame):
        """
        

        Parameters
        ----------
        bg : np.ndarray
            DESCRIPTION.
        bg_mask : np.ndarray
            DESCRIPTION.

        Returns
        -------
        None.

        """
        
        # Type checks 
        if not isinstance(frame,np.ndarray) or not (frame.dtype == np.uint16):
            raise TypeError(f'frame is type {frame.dtype} instead of {np.uint16}')

        if not isinstance(detections,pd.DataFrame):
            raise TypeError(f'detections is type {type(detections)} instead of {pd.DataFrame}')
        
        h, w = frame.shape
        det_mask = np.zeros((h, w), np.uint8)
        e = self.pix_enlarge
        for xtl, ytl, xbr, ybr in detections[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.int64):
            det_mask[max(0, ytl - e):min(h - 1, ybr + e),
                     max(0, xtl - e):min(w - 1, xbr + e)] = 255

        # The first call only stores the frame as background candidate
        if not self._bg_valid and self._n_init == 0:
            self._bg = frame.copy()
            self._bg_mask = ~det_mask
            self._n_init = 1
            return

        # Pixels far from the background are excluded from the update as well
        diff_mask = np.where(cv2.absdiff(frame, self._bg) > self.diff_thresh,
                             255, 0).astype(np.uint8)
        det_mask = det_mask | diff_mask
        self._bg_mask = self._bg_mask | ~det_mask

        bg_cand = np.where(det_mask > 0, self._bg, frame).astype(np.float32)
        decay = np.float32(self.decay)
        bg = decay * self._bg.astype(np.float32) + (np.float32(1) - decay) * bg_cand
        self._bg = np.clip(np.rint(bg), 0, 65535).astype(np.uint16)

        if not self._bg_valid and self._n_init < self.N_init - 1:
            self._n_init += 1
        if not self._bg_valid and self._n_init == self.N_init - 1:
            self._bg_valid = True

    def propose(self, frame: np.ndarray, idx: int) -> pd.DataFrame:
        """
        Thresholds |frame - background| inside mask and background mask and
        returns the bounding boxes of the 8-connected components of the
        binary image, of its closing and of its erosion (enlarged by one
        pixel). Empty until a valid background exists.
        """
        if not self._bg_valid:
            return boxes.to_detect_frame()

        diff = cv2.absdiff(frame, self._bg)
        self._bg_diff = diff
        valid = (self.mask & self._bg_mask) > 0
        binary = np.where(valid & (diff > self.diff_thresh), 255, 0).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        eroded = cv2.erode(binary, kernel)

        rows = []
        for img, pad in ((binary, 0), (closed, 0), (eroded, 1)):
            _, _, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
            for x, y, bw, bh, _ in stats[1:]:
                xtl, ytl, xbr, ybr = x, y, x + bw, y + bh
                if pad:
                    xtl, ytl = max(0, xtl - pad), max(0, ytl - pad)
                    xbr = min(img.shape[1] - 1, xbr + pad)
                    ybr = min(img.shape[0] - 1, ybr + pad)
                rows.append((xtl, ytl, xbr, ybr))

        rows = np.array(rows, np.int64).reshape(-1, 4)
        proposals = boxes.to_detect_frame(pd.DataFrame({
            'idx': np.arange(len(rows)),
            'xtl': rows[:, 0], 'ytl': rows[:, 1],
            'xbr': rows[:, 2], 'ybr': rows[:, 3],
            'w': rows[:, 2] - rows[:, 0], 'h': rows[:, 3] - rows[:, 1],
            'image_id': idx}))

        return self.finalize_proposals(proposals)

    def compile_initial_background_avg(self,
                                       frames : list,
                                       annotations : list) -> (np.ndarray,np.ndarray):
        """Average background from frames (list of np.ndarray) and their
        annotations (list of pd.DataFrame with xtl, ytl, xbr, ybr), ignoring
        the annotated boxes."""
        
        
        
        EXPAND_PX = 2
        first_frame = frames[0].astype(np.float64).copy()
        H, W = first_frame.shape[:2]
        first_annot = annotations[0]
        
        if not first_annot.empty:
            boxes = first_annot[["xtl", "ytl", "xbr", "ybr"]].copy()
            boxes["xtl"] = (boxes["xtl"] - EXPAND_PX).clip(lower=0)
            boxes["ytl"] = (boxes["ytl"] - EXPAND_PX).clip(lower=0)
            boxes["xbr"] = (boxes["xbr"] + EXPAND_PX).clip(upper=W - 1)
            boxes["ybr"] = (boxes["ybr"] + EXPAND_PX).clip(upper=H - 1)
            M_init = np.zeros((H, W), dtype=np.float64)
            
            for _, box in boxes.iterrows():
                x1, y1 = int(box["xtl"]), int(box["ytl"])
                x2, y2 = int(box["xbr"]), int(box["ybr"])
                M_init[y1:y2 + 1, x1:x2 + 1] = 1.0
                
            first_frame[M_init == 1] = np.nan
    
        nan_mask = np.isnan(first_frame)
        accumulator = np.where(nan_mask, np.nan, first_frame)   # (H, W, C)
        count = np.where(nan_mask, 0.0, 1.0)                    # (H, W)
    
        for frame, annot in zip(frames, annotations):
            frame = frame.astype(np.float64)
            if not annot.empty:
                boxes = annot[["xtl", "ytl", "xbr", "ybr"]].copy()
                boxes["xtl"] = (boxes["xtl"] - EXPAND_PX).clip(lower=0)
                boxes["ytl"] = (boxes["ytl"] - EXPAND_PX).clip(lower=0)
                boxes["xbr"] = (boxes["xbr"] + EXPAND_PX).clip(upper=W - 1)
                boxes["ybr"] = (boxes["ybr"] + EXPAND_PX).clip(upper=H - 1)
            else:
                continue
    
            M = np.zeros((H, W), dtype=np.float64)
            for _, box in boxes.iterrows():
                x1, y1 = int(box["xtl"]), int(box["ytl"])
                x2, y2 = int(box["xbr"]), int(box["ybr"])
                M[y1:y2 + 1, x1:x2 + 1] = 1.0
    
            bg_mask = (1.0 - M)                                         # (H, W)
    
            # Pixels that are still NaN in accumulator but visible in this frame:
            # initialise them directly rather than adding to NaN
            first_obs = np.isnan(accumulator) & (bg_mask == 1.0)  # (H, W)
            accumulator = np.where(
                first_obs,
                frame,
                accumulator + frame * bg_mask
            )
            count += bg_mask
        
        # Calculate background by averaging
        bg_float = np.where(count > 0, accumulator / count, 0)
        
        bg_uint16 = np.round(bg_float,decimals = 0).astype(np.uint16)
        
        # Compile a mask from the count, which is 255 everywhere where the count is
        # not equal to zero, and 0 otherwise
        bg_mask = np.where(count != 0, 1, 0).astype(np.uint8)*255
        
        return bg_uint16, bg_mask
