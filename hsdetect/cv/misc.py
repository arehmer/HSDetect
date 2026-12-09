# -*- coding: utf-8 -*-
"""
Created on Thu Apr 27 16:07:59 2023

@author: Rehmer
"""

import numpy as np

from hspy.tparray import TPArray, ArrayTypes, SensorTypes

# Kernel types of the trackers
Kernel = {'Epanechnikov':0,
          'Gaussian':1,
          'Box':2,
          'Hann':3}

def mask_circular(r:int,
                  ArrayType: ArrayTypes = None,
                  SensorType : SensorTypes = None):
    """
    Returns a centered circular mask of type np.uint8
    
    Parameters
    ----------
    r : int
        Radius in pixel.
    ArrayType : ArrayTypes
        ArrayType from hspy.tparray.ArrayTypes.

    Returns
    -------
    mask : TYPE
        DESCRIPTION.

    """
    
    # Check inputs
    if ArrayType is None and SensorType is None:
        raise ValueError('Either ArrayType or SensorType must be specified.')

    if ArrayType is not None and SensorType is not None:
        raise ValueError('Only ArrayType or SensorType must be specified.')    
    
    
    # Create instance of TPArray
    if ArrayType is not None:
        htpa = TPArray(ArrayType = ArrayType)
    if SensorType is not None:
        htpa = TPArray(SensorType = SensorType)
    
    # create circular mask
    h = htpa.height
    w = htpa.width

    center = (h/2, w/2)                         # Center of array
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - center[1])**2 + (Y - center[0])**2)

    mask = dist <= r
    
    mask = mask.astype(np.uint8)*255

    return mask    