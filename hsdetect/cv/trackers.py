"""
Created on Tue Nov 21 14:15:11 2023

@author: rehmer
"""
import numpy as np
import cv2
import pandas as pd
from typing import List
import matplotlib.pyplot as plt

from . import misc

from hsdetect import Engine

# Marker identifying this .py as a module containing engines
IS_ENGINE_MODULE = True


def build_tracker(**kwargs):
    name = kwargs.pop('name')
    if name == 'BlockTracker':
        return BlockTracker(**kwargs)
    else:
        raise Exception('Tracker ' + name + ' not known!')

import ast       
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

class Tracker(Engine):
    
    def __init__(self,
                 SensorType:int,
                 **kwargs:dict):
        """
            
        Parameters
        ----------
        width : int
            width of the frame, i.e. width of the sensor array.
        height : int
            height of the frame, i.e. height of the sensor array.

    
        Returns
        -------
        None.
    
        """
        
        
        self.SensorType = SensorType
                
    @property
    def SensorType(self):
        return self._SensorType
    
    @SensorType.setter
    def SensorType(self,SensorType:int):
        self._SensorType = SensorType

    def track(self,
              frame:np.ndarray,
              roi_annot: pd.DataFrame | pd.Series | cv2.htpa.DataFrame):
    
        # Check if inputs have proper type
        if not isinstance(frame,np.ndarray):
            raise TypeError('frame is not type nd.array')

        if not (isinstance(roi_annot,pd.DataFrame) or
                isinstance(roi_annot,pd.Series) or
                isinstance(roi_annot,cv2.htpa.df_row)):
            raise TypeError('roi has wrong type')

        if not frame.dtype == np.uint16:
            raise TypeError('frame is not type uint16')
            
        # Convert roi from pd.Series to cv.htpa.df_row
        if not isinstance(roi_annot, cv2.htpa.DataFrame):
            roi_annot_cv = misc.pd_to_cv2_htpa_row_detect(roi_annot)
        else:
            roi_annot_cv = roi_annot

        # Pass to Cpp instance and retrieve result
        roi_tracked_cv = self.cv_tracker.track(frame,
                                               roi_annot_cv)
        
        # Convert result back to python datatype
        roi_tracked = misc.cv2_row_detect_to_pd_Series(roi_tracked_cv)
        
        roi_tracked = pd.DataFrame(roi_tracked).transpose()
        
        return roi_tracked
    
    def save(self)->dict:
        """
        Standard save method, which only stores properties.

        Returns
        -------
        dict.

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


class BlockTracker(Tracker):
    
    name = 'BlockTracker'
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        SensorType = attr_dict.pop('SensorType',None)
        super(BlockTracker, self).__init__(SensorType,
                                           **attr_dict)
        
        self.pix_shift = attr_dict.pop('pix_shift',(1,))  
        self.MotionModel = attr_dict.pop('MotionModel',cv2.htpa.Unconstrained)  
        
        # At this point, the only kernel implemented/tested is Epanechnikov
        # Therefore hardcode this kernel at this point
        self.kernel = misc.Kernel['Epanechnikov']
        
        # Initialize OpenCV instance of that class
        self.initialize_cpp_instance()
        
    @property
    def pix_shift(self):
        return self._pix_shift
    
    @pix_shift.setter
    def pix_shift(self,pix_shift: tuple):
        
        # Check input has proper type
        if not isinstance(pix_shift,tuple):
            raise TypeError('pix_shift must be <tuple>')
        
        self._pix_shift = pix_shift 
        
    

    @property
    def kernel(self):
        return self._kernel
    
    @kernel.setter
    def kernel(self,kernel:int):
        
        # Assign value to property
        self._kernel = kernel       
        
    @property
    def MotionModel(self):
        return self._MotionModel
    
    @MotionModel.setter
    def MotionModel(self,MotionModel:int):
        
        # Assign value to property
        self._MotionModel = MotionModel
         
    def initialize_cpp_instance(self):
        
        self.cv_tracker = cv2.htpa.BlockTracker(self.SensorType,
                                                self.pix_shift,
                                                self.kernel,
                                                self.MotionModel)
        
    def init_tracking_target(self,
                             frame:np.ndarray,
                             roi_annot: pd.DataFrame | cv2.htpa.DataFrame):
    
        # Check if inputs have proper type
        if not isinstance(frame,np.ndarray):
            raise TypeError('frame is not type nd.array')

        if not (isinstance(roi_annot,pd.DataFrame) or
                isinstance(roi_annot,cv2.htpa.df_row)):
            raise TypeError('roi has wrong type')

        if not frame.dtype == np.uint16:
            raise TypeError('frame is not type uint16')
            
        # Convert roi from pd.Series to cv.htpa.df_row
        if not isinstance(roi_annot, cv2.htpa.DataFrame):
            roi_annot_cv = misc.pd_to_cv2_htpa_row_detect(roi_annot)
        else:
            roi_annot_cv = roi_annot
        
        self.cv_tracker.init_tracking_target(frame,
                                             roi_annot_cv)
