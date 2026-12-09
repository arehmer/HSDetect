# -*- coding: utf-8 -*-
"""
Created on Wed Jan  4 16:17:19 2023

@author: Rehmer
"""

import cv2
import numpy as np

import pandas as pd

from hsdetect import Engine


# Marker identifying this .py as a module containing engines
IS_ENGINE_MODULE = True

def build_feature_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'FeatureEngineEnsemble':
        return FeatureEngineEnsemble(**kwargs)
    elif name == 'FeatEngHOG':
        return FeatEngHOG(**kwargs)
    elif name == 'FeatEngHist':
        return FeatEngHist(**kwargs)
    elif name == 'FeatEngStat':
        return FeatEngStat(**kwargs)
    else:
        raise TypeError('Feature Engine ' + name + ' not known!')

import ast       
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

class FeatureEngine(Engine):
    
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
        
    def get_features(self,
                     img:np.ndarray,
                     mask:np.ndarray,
                     bboxes:pd.DataFrame | pd.Series)->np.ndarray:
        """Feature matrix (n_boxes, n_features) float32 of the boxes in img."""
        img = img.astype(np.uint16)
        if isinstance(bboxes, pd.Series):
            bboxes = bboxes.to_frame().T

        X_feat = np.zeros((len(bboxes), self.n_features()), np.float32)
        for r, (xtl, ytl, w, h) in enumerate(
                bboxes[['xtl', 'ytl', 'w', 'h']].to_numpy(np.int64)):
            X_feat[r] = self.process_roi(img[ytl:ytl + h, xtl:xtl + w],
                                         mask[ytl:ytl + h, xtl:xtl + w])
        return X_feat

    def get_features_roi(self,
                         roi:np.ndarray,
                         roi_mask:np.ndarray,
                         roi_annot:pd.DataFrame | pd.Series = None)->np.ndarray:
        """Feature vector (1, n_features) float32 of a single region."""
        if not roi.dtype == np.uint16:
            raise TypeError('roi is not type uint16')
        return self.process_roi(roi, roi_mask).reshape(1, -1)

    def process_roi(self, roi:np.ndarray, roi_mask:np.ndarray)->np.ndarray:
        raise NotImplementedError()

    def save(self):
        '''
        Returns all non-private an non-builtin attributes of this class
        as a dictionary with the purpose of reloading this instance from the
        attribute dictionary. 

        Returns
        -------
        None.

        '''
        
        
        
        # Get all names of properties of the instance by doing
        properties = []
        for name in dir(self):
            
            # Get the attribute:
            attr = getattr(self.__class__, name, None)
            
            # Check if it is a property of the class (including base classes)
            if isinstance(attr, property):
            
                try:
                    # Check if it is a property of the isntance
                    getattr(self, name)
                    is_property = True
                    
                except:
                    is_property = False
            else:
                is_property = False
                
            if is_property:
                properties.append(name)

                
        # Loop through all properties and add them to the attribute dictionary
        # according to their type
        attr_dict = {}
        for name in properties:
            
            # get the attribute, i.e. its value
            prop = getattr(self, name, None)
    
            # Check if the property has a save() method itself
            save_method = getattr(prop, "save", None)
                
            # If the save method is callable, execute it
            if callable(save_method):
                # If its a callable save method, call it
                attr_dict[name] = {}
                attr_dict[name] = save_method()
            else:
                attr_dict[name] = prop

                
        # Append name, which is not a property
        attr_dict['name'] = self.name
        
        return attr_dict
    
class FeatureEngineEnsemble(FeatureEngine):
    
    name = 'FeatureEngineEnsemble'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        SensorType = attr_dict.pop('SensorType',None)
        super(FeatureEngineEnsemble, self).__init__(SensorType,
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
    
    
    def engines(self):
        return [e for e in (self.engine1, self.engine2, self.engine3,
                            self.engine4, self.engine5) if e is not None]

    def n_features(self):
        return sum(e.n_features() for e in self.engines())

    def process_roi(self, roi:np.ndarray, roi_mask:np.ndarray)->np.ndarray:
        return np.concatenate([e.process_roi(roi, roi_mask) for e in self.engines()])

    def _init_engine(self,engine):
        
        if engine is None:
            return None
        elif isinstance(engine, dict):
            return build_feature_engine(**engine)
        elif isinstance(engine,FeatureEngine):
            return engine
        else:
            raise Exception('Feature Engine not recognized.')
        
    def get_engine_features(self,**kwargs)->dict:
        '''
        Applies every feature engine in the ensemble individually to a given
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
        engine_features = {}
               
        for eng,e in zip(engines,range(len(engines))):
            
            if eng is not None:
                
                engine_features[e] = eng.get_features(**kwargs)
                
            else:
                
                engine_features[e] = None               
                
        return engine_features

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

class FeatEngHOG(FeatureEngine):
    
    name = 'FeatEngHOG'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        super(FeatEngHOG, self).__init__(attr_dict['SensorType']) 
                
        self.dw_size = attr_dict.pop('dw_size',(6,12))   
        self.cell_size = attr_dict.pop('cell_size',2)                             # size of quadratic cell for which histogram is calculated
        self.block_size = attr_dict.pop('block_size',4)                           # size of quadratic block over which cell-histograms are normalized. Must be multiple of cell_size
        self.block_stride = attr_dict.pop('block_stride',2)                       # increment by which block is shifted during block normalization
        self.n_bins  = attr_dict.pop('n_bins',18)
        self.signedGradient  = attr_dict.pop('signedGradient',True)
        self.n_padding  = attr_dict.pop('n_padding',0)
        
    @property
    def dw_size(self):
        return self._dw_size
    @dw_size.setter
    def dw_size(self,dw_size:int):
        self._dw_size = dw_size

    @property
    def cell_size(self):
        return self._cell_size
    @cell_size.setter
    def cell_size(self,cell_size:int):
        self._cell_size = cell_size
        
    @property
    def block_size(self):
        return self._block_size
    @block_size.setter
    def block_size(self,block_size:int):
        self._block_size = block_size

    @property
    def block_stride(self):
        return self._block_stride
    @block_stride.setter
    def block_stride(self,block_stride:int):
        self._block_stride = block_stride

    @property
    def n_bins(self):
        return self._n_bins
    @n_bins.setter
    def n_bins(self,n_bins:int):
        self._n_bins = n_bins
        
    @property
    def signedGradient(self):
        return self._signedGradient
    @signedGradient.setter
    def signedGradient(self,signedGradient:bool):
        self._signedGradient = signedGradient

    @property
    def n_padding(self):
        return self._n_padding
    @n_padding.setter
    def n_padding(self,n_padding:int):
        self._n_padding = n_padding
        
    def _hog(self):
        params = (tuple(self.dw_size), self.block_size, self.block_stride,
                  self.cell_size, self.n_bins, bool(self.signedGradient))
        if getattr(self, '_hog_params', None) != params:
            for size in (self.cell_size, self.block_size, self.block_stride):
                if size % 2 != 0:
                    raise ValueError('cell_size, block_size and block_stride must be even.')
            self._hog_desc = cv2.HOGDescriptor(
                tuple(self.dw_size), (self.block_size, self.block_size),
                (self.block_stride, self.block_stride),
                (self.cell_size, self.cell_size), self.n_bins,
                1, -1, cv2.HOGDescriptor_L2Hys, 0.2, False, 64,
                bool(self.signedGradient))
            self._hog_params = params
        return self._hog_desc

    def n_features(self):
        return int(self._hog().getDescriptorSize())

    def process_roi(self, roi:np.ndarray, roi_mask:np.ndarray)->np.ndarray:
        """HOG of the region resized to dw_size and min-max scaled to 0..255."""
        roi = cv2.resize(roi, tuple(self.dw_size))
        roi = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        return self._hog().compute(roi).reshape(-1)

class FeatEngHist(FeatureEngine):
    
    name = 'FeatEngHist'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        super(FeatEngHist, self).__init__(attr_dict['SensorType']) 
    
        self.N = attr_dict.pop('N',0)
        self.dKStart = attr_dict.pop('dKStart',0)
        self.dKEnd = attr_dict.pop('dKEnd',0)
        self.RoINorm = attr_dict.pop('RoINorm',0)
        self.HistNorm = attr_dict.pop('HistNorm',0)

    @property
    def N(self):
        return self._N
    @N.setter
    def N(self,N:int):
        self._N = N
               
    @property
    def dKStart(self):
        return self._dKStart
    @dKStart.setter
    def dKStart(self,dKStart:int):
        self._dKStart = dKStart
        
    @property
    def dKEnd(self):
        return self._dKEnd
    @dKEnd.setter
    def dKEnd(self,dKEnd:int):
        self._dKEnd = dKEnd
        
    @property
    def RoINorm(self):
        return self._RoINorm
    @RoINorm.setter
    def RoINorm(self,RoINorm:bool):
        self._RoINorm = RoINorm
        
    @property
    def HistNorm(self):
        return self._HistNorm
    @HistNorm.setter
    def HistNorm(self,HistNorm:bool):
        self._HistNorm = HistNorm
        
    def n_features(self):
        return int(self.N)

    def process_roi(self, roi:np.ndarray, roi_mask:np.ndarray)->np.ndarray:
        """
        Histogram with N bins of the region, either min-max scaled to 0..255
        (RoINorm) or over dKStart..dKEnd. With HistNorm the histogram is
        divided by its sum and square-rooted.
        """
        if self.RoINorm:
            img = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            hist_range = [0, 256]
        else:
            img = roi.astype(np.float32)
            hist_range = [float(self.dKStart), float(self.dKEnd + 1)]
        hist = cv2.calcHist([img], [0], None, [int(self.N)], hist_range).reshape(-1)

        if self.HistNorm:
            l1 = float(hist.sum())
            if l1 >= np.finfo(np.float64).eps:
                hist = np.sqrt(hist / np.float32(l1))
        return hist

class FeatEngStat(FeatureEngine):
    
    name = 'FeatEngStat'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        super(FeatEngStat, self).__init__(attr_dict['SensorType']) 
    
        self.pmin = attr_dict.pop('pmin',0)
        self.pmax = attr_dict.pop('pmax',0)
        self.pcenter = attr_dict.pop('pcenter',0)
        self.peccentr = attr_dict.pop('peccentr',0)
        self.pelong = attr_dict.pop('pelong',0)
        self.piso = attr_dict.pop('piso',0)

    @property
    def pmin(self):
        return self._pmin
    @pmin.setter
    def pmin(self, pmin: bool):
        self._pmin = pmin
    
    
    @property
    def pmax(self):
        return self._pmax  
    @pmax.setter
    def pmax(self, pmax: bool):
        self._pmax = pmax
    
    
    @property
    def pcenter(self):
        return self._pcenter
    @pcenter.setter
    def pcenter(self, pcenter: bool):
        self._pcenter = pcenter
    
    
    @property
    def peccentr(self):
        return self._peccentr
    @peccentr.setter
    def peccentr(self, peccentr: bool):
        self._peccentr = peccentr
    
    
    @property
    def pelong(self):
        return self._pelong
    @pelong.setter
    def pelong(self, pelong: bool):
        self._pelong = pelong
    
    
    @property
    def piso(self):
        return self._piso
    @piso.setter
    def piso(self, piso: bool):
        self._piso = piso
        
    def n_features(self):
        return int(bool(self.pmin) + bool(self.pmax) + 2 * bool(self.pcenter)
                   + bool(self.peccentr) + bool(self.pelong) + bool(self.piso))

    def process_roi(self, roi:np.ndarray, roi_mask:np.ndarray)->np.ndarray:
        """
        Min and max value, intensity weighted center relative to the region
        size and eccentricity, elongation and isotropy from the eigenvalues
        of the intensity weighted covariance (intensities minus minimum).
        """
        eps = np.finfo(np.float64).eps
        vmin, vmax = float(roi.min()), float(roi.max())
        x = []
        if self.pmin:
            x.append(vmin)
        if self.pmax:
            x.append(vmax)

        m = cv2.moments(roi.astype(np.float64) - vmin, False)
        if self.pcenter:
            cx = cy = 0.0
            if abs(m['m00']) > eps:
                cx = m['m10'] / m['m00'] / roi.shape[1]
                cy = m['m01'] / m['m00'] / roi.shape[0]
            x += [cx, cy]

        lambda0 = lambda1 = 0.0
        if self.peccentr or self.pelong or self.piso:
            with np.errstate(divide='ignore', invalid='ignore'):
                cov = np.array([[m['mu20'], m['mu11']],
                                [m['mu11'], m['mu02']]]) / m['m00']
            if np.all(np.isfinite(cov)):
                _, ev, _ = cv2.eigen(cov)
                lambda0, lambda1 = float(ev[0, 0]), float(ev[1, 0])

        eccentricity = elongation = isotropy = 0.0
        if lambda0 > eps:
            ratio = lambda1 / lambda0
            eccentricity = np.sqrt(1.0 - ratio)
            elongation = lambda0 / lambda1 if lambda1 > eps else 0.0
            isotropy = ratio
        if self.peccentr:
            x.append(eccentricity)
        if self.pelong:
            x.append(elongation)
        if self.piso:
            x.append(isotropy)

        return np.array(x, np.float32)
