# -*- coding: utf-8 -*-
"""
Created on Thu Oct 19 08:34:59 2023

@author: rehmer
"""

from threading import Thread, Condition
from queue import Queue
import time

from hspytools.ipc.threads_base import RWThread, RWThread_R1
from hspytools.tparray import TPArray
from hsdetect.cv.tracktors import Tracktor
from hsdetect.cv.detectors import Detector

# Only for debugging:
import numpy as np
from pathlib import Path


class ProcessingThread(RWThread_R1):
    
    def __init__(self,
                 name : str,
                 detector:Detector,
                 write_buffer:Queue,
                 read_buffer:Queue,
                 **kwargs):
        
        self.detector = detector
        
        self.tparray = TPArray(SensorType = detector.SensorType)
        
        self.num_pix = len(self.tparray._pix)
        self.t0 = time.time()
        
        
        # Call parent class
        super().__init__(name = name,
                         read_buffer = read_buffer,
                         write_buffer = write_buffer,
                         **kwargs)
        
    def _target(self):
        
        # Get result from upstream thread
        data = self.read_buffer.get()
        
        
        # Check success flag of upstream thread
        if data['success'] is True:
            
            # If not, perform tracking
            if 'pix_dK' in data.keys():
                frame = data['pix_dK']
            elif 'frame' in data.keys():
                frame = data['frame']
            
            # Reshape if not the proper size
            if frame.ndim == 1:
                frame = frame[0:self.num_pix]
                frame = frame.reshape(self.tparray._npsize)
            
            # For debugging: print image_id
            # print(result['image_id'])
            # Apply Tracktor
            try:
                data_processed  = self.detector.process({'frame' : frame,
                                                         'idx' : data['image_id']})
                data.update(data_processed)
                       
            except Exception as e:
                print(f"[{self.name}] {e}")  
                
                # Set success flag to False in case of failure
                data['success'] = False
                
        else:
            
            # If upstream thread failed, set success flag to False
            data['success'] = False
        
        # self.image_id = self.image_id + 1
        
        # Return dict
        return data
