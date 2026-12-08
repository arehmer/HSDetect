import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
# from pathlib import Path

# from sklearn.model_selection import cross_val_score

# from hspytools.tparray import TPArray

from collections import defaultdict


from hspytools.cv.seg import OtsuSeg

from hsdetect.cv.misc import IoU 
from . import misc



from hspy.tparray import TPArray

import hsdetect

from hsdetect.cv.preproc_engines import PreprocEngine,build_preprocessing_engine
from hsdetect.cv.postproc_engines import PostprocEngine,build_postprocessing_engine
from hsdetect.cv.proposal_engines import ProposalEngine,build_proposal_engine, BackSub
from hsdetect.cv.feature_engines import FeatureEngine,build_feature_engine
from hsdetect.cv.classifier_engine import ClassifierEngine,build_classifier_engine


from hsdetect import Engine

# Marker identifying this .py as a module containing engines
IS_ENGINE_MODULE = True

def build_detector(**kwargs):
    name = kwargs.pop('name')
    if name == 'SubDetector':
        return SubDetector(**kwargs)
    elif name == 'OneScaleDetector':
        return OneScaleDetector(**kwargs)
    else:
        raise TypeError('Unknown Detector Type!')
        
import ast       
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]


            

# Detector base class
class Detector(Engine):
    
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
    
    def process(self,data,**kwargs):
        if isinstance(data,dict):
            return self._process_frame(frame = data['frame'],
                                       idx = data['idx'],
                                       **kwargs)
        else:
            raise NotImplementedError()
    
# SubDetector, consisting of a feature engine and a classifier engine. To be 
# used within other detector classes, that provide pre-processing and proposal
# engines
class SubDetector(Detector):
    
    name = 'SubDetector'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class (Detector)
        SensorType = attr_dict.pop('SensorType',None)
        super(SubDetector, self).__init__(SensorType,
                                          **attr_dict)
        
        # -------------------------- Attributes -------------------------------
        self.winSize = attr_dict.pop('winSize',None)
        
        ################## Engines ###########################################
        self.feature_engine = attr_dict.pop('feature_engine',None)
        self.classifier_engine = attr_dict.pop('classifier_engine',None)
        
        # ----------------------- Initialize Cpp instance --------------------
        if hasattr(self.classifier_engine, 'cv_classifier_engine'):
            self.initialize_cpp_instance()

    def initialize_cpp_instance(self):
               
        self.cv_detector = cv2.htpa.SubDetector(self.winSize,
                                                self.feature_engine.cv_feature_engine,
                                                self.classifier_engine.cv_classifier_engine)
    

    @property
    def winSize(self):
        return self._winSize
    @winSize.setter
    def winSize(self,winSize:tuple):
        if not isinstance(winSize,tuple):
            raise TypeError('winSize must be a tuple (w,h)')
        
        self._winSize = winSize

    @property
    def feature_engine(self):
        return self._feature_engine
    @feature_engine.setter
    def feature_engine(self,feature_eng):
        if feature_eng is None:
            self._feature_engine = None
        elif isinstance(feature_eng,dict):
            self._feature_engine = build_feature_engine(**feature_eng)
        elif isinstance(feature_eng,FeatureEngine):
            self._feature_engine = feature_eng
        else:
            raise Exception('Feature engine not recognized.')
        
    @property
    def classifier_engine(self):
        return self._classifier_engine    
    @classifier_engine.setter
    def classifier_engine(self,classifier_eng):
        if classifier_eng is None:
            self._classifier_engine = None
        elif isinstance(classifier_eng, dict):
            self._classifier_engine = build_classifier_engine(**classifier_eng)
        elif isinstance(classifier_eng,ClassifierEngine):
            self._classifier_engine = classifier_eng
        else:
            raise Exception('Classifier engine not recognized.')
            
    
    def process(self, data, **kwargs):
        raise NotImplementedError('Subdetector has no process method!')

    
class OneScaleDetector(Detector):

    name = 'OneScaleDetector'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class (Detector)
        SensorType = attr_dict.pop('SensorType',None)
        super(OneScaleDetector, self).__init__(SensorType,
                                          **attr_dict)
        
        ################## Engines ###########################################
        self.preproc_engine = attr_dict.pop('preproc_engine',None)
        self.proposal_engine = attr_dict.pop('proposal_engine',None)
        self.postproc_engine = attr_dict.pop('postproc_engine',None)
        
        # ------------------------- SubDetector ------------------------------
        self.SubDetector = attr_dict.pop('SubDetector',None)
        
        self.initialize_cpp_instance()
        
    
    def initialize_cpp_instance(self):
               
        self.cv_detector = \
            cv2.htpa.OneScaleDetector(self.SensorType,
                                      self.SubDetector.cv_detector,
                                      self.preproc_engine.cv_preproc_engine,
                                      self.proposal_engine.cv_proposal_engine,
                                      self.postproc_engine.cv_postproc_engine)
    
        
    @property
    def preproc_engine(self):
        return self._preproc_engine  
    @preproc_engine.setter
    def preproc_engine(self,preproc_eng):
        if preproc_eng is None:
            self._preproc_engine = None
        elif isinstance(preproc_eng, dict):
            self._preproc_engine = build_preprocessing_engine(**preproc_eng)
        elif isinstance(preproc_eng,PreprocEngine):
            self._preproc_engine = preproc_eng
        else:
            raise Exception('Preprocessing engine not recognized.')
    
    @property
    def proposal_engine(self):
        return self._proposal_engine  
    @proposal_engine.setter
    def proposal_engine(self,prop_eng):
        if prop_eng is None:
            self._proposal_engine = None
        elif isinstance(prop_eng, dict):
            self._proposal_engine = build_proposal_engine(**prop_eng)
        elif isinstance(prop_eng,ProposalEngine):
            self._proposal_engine = prop_eng
        else:
            raise Exception('Proposal engine not recognized.')
            
    @property
    def postproc_engine(self):
        return self._postproc_engine
    @postproc_engine.setter
    def postproc_engine(self,postproc_eng):
        if postproc_eng is None:
            self._postproc_engine = None
        elif isinstance(postproc_eng, dict):
            self._postproc_engine = build_postprocessing_engine(**postproc_eng)
        elif isinstance(postproc_eng,PostprocEngine):
            self._postproc_engine = postproc_eng
        else:
            raise Exception('Post-processing engine not recognized.')

    @property
    def SubDetector(self):
        return self._SubDetector
    @SubDetector.setter
    def SubDetector(self,SubDet):
        if SubDet is None:
            self._SubDetector = None
        elif isinstance(SubDet, dict):
            self._SubDetector = build_detector(**SubDet)
        elif isinstance(SubDet,SubDetector):
            self._SubDetector = SubDet
        else:
            raise Exception('SubDetector not recognized.')
    
    def _process_frame(self,
                       frame:np.ndarray,
                       idx:int,
                       **kwargs:dict) -> dict:
        
        # Get keyword arguments
        gt_annot = kwargs.pop('gt_annot',None)
        update_bg = kwargs.pop('update_bg',False)
        use_gt = kwargs.pop('use_gt',True)
        
        frame = frame.astype(np.uint16)
        
        det_cv, frame_pre = self.cv_detector.process_frame(frame,
                                                           idx,
                                                           True,
                                                           True)
        
        # Convert to pd.DataFrame
        det = misc.cv2_to_pd_DataFrame(det_cv)
                    
        # Name index "id" for compatiblity with all other classes
        det.index.rename('id',inplace=True)

        # Prepare dictionary for return
        return_dict = {'frame_pre':frame_pre,
                       'idx_pre':None,
                       'detections': det}
        
        # Add background to return dict if BackSub is applied
        if isinstance(self.proposal_engine, hsdetect.cv.proposal_engines.BackSub):
            return_dict['bg'] = \
                self.proposal_engine.cv_proposal_engine._bg
            return_dict['bg_mask'] = \
                self.proposal_engine.cv_proposal_engine._bg_mask
                
        # If the ProposalEngine uses background subtraction, update the 
        # background
        if isinstance(self.proposal_engine, hsdetect.cv.proposal_engines.BackSub):
            if update_bg:
                # Use the given annotations background updating
                if use_gt:
                    detections = gt_annot
                # Use the predictions for background updating
                else:
                    detections = return_dict['detections']
                    
                self.proposal_engine.update_bg(return_dict['frame_pre'],
                                               detections)
        
        return return_dict
