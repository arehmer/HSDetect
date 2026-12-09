"""
Created on Tue Nov 21 14:15:11 2023

@author: rehmer
"""
import numpy as np
import cv2
import pandas as pd

from hspy.tparray import TPArray

from . import misc, boxes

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
        self._tparray = TPArray(SensorType=SensorType)
                
    @property
    def SensorType(self):
        return self._SensorType
    
    @SensorType.setter
    def SensorType(self,SensorType:int):
        self._SensorType = SensorType

    def track(self,
              frame:np.ndarray,
              roi_annot: pd.DataFrame | pd.Series) -> pd.DataFrame:
        """Tracks the target into frame, starting from the box roi_annot.
        Returns the box as one-row detection DataFrame."""
        if not isinstance(frame,np.ndarray) or not frame.dtype == np.uint16:
            raise TypeError('frame is not a uint16 np.ndarray')

        roi = boxes.to_detect_frame(roi_annot)
        box = roi.loc[0, ['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.int64)
        xtl, ytl, xbr, ybr = self.track_box(frame, tuple(int(v) for v in box))
        roi[['xtl', 'ytl', 'xbr', 'ybr', 'w', 'h']] = [xtl, ytl, xbr, ybr,
                                                      xbr - xtl, ybr - ytl]
        return roi

    def track_box(self, frame:np.ndarray, box:tuple) -> tuple:
        raise NotImplementedError()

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

    # Motion models
    Unconstrained = 0
    LRTDcoupled = 1
    LRTDcoupled_rconst = 2
    
    def __init__(self,**attr_dict):
        
        # Call constructor of parent class
        SensorType = attr_dict.pop('SensorType',None)
        super(BlockTracker, self).__init__(SensorType,
                                           **attr_dict)
        
        self.pix_shift = attr_dict.pop('pix_shift',(1,))  
        self.MotionModel = attr_dict.pop('MotionModel',BlockTracker.Unconstrained)

        # The only kernel implemented is Epanechnikov
        self.kernel = misc.Kernel['Epanechnikov']

        self.sigma_dist = 1.0
        self.q_model = None
        
    @property
    def pix_shift(self):
        return self._pix_shift
    
    @pix_shift.setter
    def pix_shift(self,pix_shift: tuple):
        
        # Check input has proper type
        if not isinstance(pix_shift,tuple):
            raise TypeError('pix_shift must be <tuple>')
        
        self._pix_shift = pix_shift
        self._shifts = [(0, 0)]
        for s in pix_shift:
            self._shifts += [(0, -s), (0, s), (-s, 0), (s, 0),
                             (-s, -s), (s, -s), (-s, s), (s, s)]
        
    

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
         
    def init_tracking_target(self,
                             frame:np.ndarray,
                             roi_annot: pd.DataFrame | pd.Series):
        """Builds the target model from the box roi_annot in frame."""
        if not isinstance(frame,np.ndarray) or not frame.dtype == np.uint16:
            raise TypeError('frame is not a uint16 np.ndarray')
        roi = boxes.to_detect_frame(roi_annot)
        xtl, ytl, w, h = roi.loc[0, ['xtl', 'ytl', 'w', 'h']].to_numpy(np.int64)
        self.init_target(frame, (int(xtl), int(ytl), int(w), int(h)))

    def init_target(self, frame:np.ndarray, roi:tuple):
        """
        Target model of the region roi = (x, y, w, h): its four corner blocks
        of half the region size, each with its pixels, the Epanechnikov
        weights of these pixels within the region and its position.
        """
        x, y, w, h = roi
        if self.kernel != misc.Kernel['Epanechnikov']:
            raise NotImplementedError('Only the Epanechnikov kernel is implemented.')
        weights = epanechnikov_kernel(w + 2, h + 2)[1:h + 1, 1:w + 1]
        pix = frame[y:y + h, x:x + w]

        bw, bh = w // 2, h // 2
        corners = {'tl': (0, 0), 'bl': (0, h - bh),
                   'br': (w - bw, h - bh), 'tr': (w - bw, 0)}
        self.q_model = {'hw_ratio': np.float32(h) / np.float32(w)}
        for name, (bx, by) in corners.items():
            self.q_model[name] = {
                'xy': [x + bx, y + by],
                'B': pix[by:by + bh, bx:bx + bw].copy(),
                'B_weights': weights[by:by + bh, bx:bx + bw].copy(),
                'avg_dist': 0.0}

    def track_box(self, frame:np.ndarray, box:tuple) -> tuple:
        """
        Moves every block to the shift with the lowest weighted mean absolute
        difference to its model, combines the block shifts according to the
        motion model and returns the box (xtl, ytl, xbr, ybr) around the
        shifted blocks.
        """
        if self.q_model is None:
            raise RuntimeError('init_tracking_target() must be called first.')
        names = ('tl', 'bl', 'br', 'tr')
        matches = {n: self._block_matching(frame, self.q_model[n]) for n in names}
        shifts = self._apply_motion_model(matches, box)

        h_frame, w_frame = frame.shape
        for n in names:
            block = self.q_model[n]
            block['avg_dist'] = (block['avg_dist'] + matches[n][1]) / 2
            bh, bw = block['B'].shape
            # Keep the block inside the frame
            x = block['xy'][0] + shifts[n][0]
            y = block['xy'][1] + shifts[n][1]
            x = max(min(x, w_frame - bw), 0)
            y = max(min(y, h_frame - bh), 0)
            block['xy'] = [x, y]

        q = self.q_model
        bh, bw = q['tl']['B'].shape
        xtl = min(q['tl']['xy'][0], q['bl']['xy'][0])
        xbr = max(q['tr']['xy'][0], q['br']['xy'][0]) + bw
        ytl = min(q['tl']['xy'][1], q['tr']['xy'][1])
        ybr = max(q['bl']['xy'][1], q['br']['xy'][1]) + bh
        return xtl, ytl, xbr, ybr

    def _block_matching(self, frame:np.ndarray, block:dict) -> tuple:
        """Shift and distance of the best match of block in frame."""
        B, Bw = block['B'], block['B_weights']
        bh, bw = B.shape
        h_frame, w_frame = frame.shape
        best = None
        for dx, dy in self._shifts:
            x, y = block['xy'][0] + dx, block['xy'][1] + dy
            if x < 0 or y < 0 or x + bw > w_frame or y + bh > h_frame:
                continue
            diff = cv2.absdiff(B, frame[y:y + bh, x:x + bw]).astype(np.float32)
            dist = np.float32(np.float32(np.sum(diff * Bw, dtype=np.float64))
                              / np.float32(bw * bh))
            if best is None or dist < best[1]:
                best = ((dx, dy), dist)
        return best if best is not None else ((0, 0), np.float32(0))

    def _apply_motion_model(self, matches:dict, box:tuple) -> dict:
        if self.MotionModel == BlockTracker.Unconstrained:
            return self._unconstrained_motion(matches)
        if self.MotionModel == BlockTracker.LRTDcoupled:
            return self._lrtdcoupled_motion(matches)
        if self.MotionModel == BlockTracker.LRTDcoupled_rconst:
            return self._lrtdcoupled_rconst_motion(matches, box)
        raise ValueError(f'Unknown MotionModel {self.MotionModel}')

    def _unconstrained_motion(self, matches:dict) -> dict:
        """Every block moves by a mix of its own shift and the mean shift of
        all blocks, both weighted by the block's relative match quality."""
        names = ('tl', 'bl', 'br', 'tr')
        dist = {n: float(matches[n][1]) for n in names}
        shift = {n: np.array(matches[n][0], np.float64) for n in names}
        dist_sum = sum(dist.values())
        w = {n: 0.0 for n in names}
        if dist_sum != 0.0:
            w = {n: 1 - dist[n] / dist_sum for n in names}
            w_sum = sum(w.values())
            w = {n: w[n] / w_sum for n in names}
        avg = sum(w[n] * shift[n] for n in names)
        return {n: tuple(int(_round(v)) for v in w[n] * shift[n] + (1.0 - w[n]) * avg)
                for n in names}

    def _side_shifts(self, matches:dict):
        conf = {n: np.exp(-float(matches[n][1]) / self.sigma_dist) for n in matches}
        sx = {n: float(matches[n][0][0]) for n in matches}
        sy = {n: float(matches[n][0][1]) for n in matches}

        def wavg(a, wa, b, wb):
            return (wa * a + wb * b) / (wa + wb) if wa + wb > 0 else 0.0

        dx_left = wavg(sx['tl'], conf['tl'], sx['bl'], conf['bl'])
        dx_right = wavg(sx['tr'], conf['tr'], sx['br'], conf['br'])
        dy_top = wavg(sy['tl'], conf['tl'], sy['tr'], conf['tr'])
        dy_bottom = wavg(sy['bl'], conf['bl'], sy['br'], conf['br'])
        return conf, dx_left, dx_right, dy_top, dy_bottom

    @staticmethod
    def _corner_shifts(dx_left, dx_right, dy_top, dy_bottom) -> dict:
        l, r, t, b = (int(_round(v)) for v in (dx_left, dx_right, dy_top, dy_bottom))
        return {'tl': (l, t), 'bl': (l, b), 'br': (r, b), 'tr': (r, t)}

    def _lrtdcoupled_motion(self, matches:dict) -> dict:
        """Left/right and top/bottom blocks move together; the size change
        is corrected towards the height/width ratio of the target model."""
        conf, dx_left, dx_right, dy_top, dy_bottom = self._side_shifts(matches)
        hw = float(self.q_model['hw_ratio'])
        dW = dx_right - dx_left
        dH = dy_bottom - dy_top
        if hw * abs(dW) > abs(dH) * 1.1:
            dW_exp = dH / hw
            c_right = conf['tr'] + conf['br']
            c_left = conf['tl'] + conf['bl']
            dx_avg = (c_left * dx_left + c_right * dx_right) / (c_left + c_right)
            dx_left, dx_right = dx_avg - 0.5 * dW_exp, dx_avg + 0.5 * dW_exp
        elif abs(dH) * 0.9 > abs(dW) * hw:
            dH_exp = hw * dW
            c_top = conf['tl'] + conf['tr']
            c_bottom = conf['bl'] + conf['br']
            dy_avg = (c_top * dy_top + c_bottom * dy_bottom) / (c_top + c_bottom + 1e-6)
            dy_top, dy_bottom = dy_avg - 0.5 * dH_exp, dy_avg + 0.5 * dH_exp
        return self._corner_shifts(dx_left, dx_right, dy_top, dy_bottom)

    def _lrtdcoupled_rconst_motion(self, matches:dict, box:tuple) -> dict:
        """Like LRTDcoupled, but the resulting box keeps the height/width
        ratio of the target model within a tolerance of 10 %."""
        conf, dx_left, dx_right, dy_top, dy_bottom = self._side_shifts(matches)
        q = self.q_model
        hw = float(q['hw_ratio'])
        shifts = self._corner_shifts(dx_left, dx_right, dy_top, dy_bottom)
        xy = {n: (q[n]['xy'][0] + shifts[n][0], q[n]['xy'][1] + shifts[n][1])
              for n in shifts}
        bh, bw = q['tl']['B'].shape
        W = max(xy['br'][0], xy['tr'][0]) + bw - min(xy['tl'][0], xy['bl'][0])
        H = max(xy['bl'][1], xy['br'][1]) + bh - min(xy['tl'][1], xy['tr'][1])

        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        tol = float(np.float32(0.1))
        if hw * W > H * (1.0 + tol):
            dW_exp = H * (1.0 + tol) / hw - box_w
            dx_left, dx_right = _round(dx_left), _round(dx_right)
            c_right = conf['tr'] + conf['br']
            c_left = conf['tl'] + conf['bl']
            dx_avg = (c_left * dx_left + c_right * dx_right) / (c_left + c_right + 1e-6)
            dx_left, dx_right = dx_avg - 0.5 * dW_exp, dx_avg + 0.5 * dW_exp
        elif H * (1.0 - tol) > W * hw:
            dH_exp = (hw * W) / (1.0 - tol) - box_h
            dy_top, dy_bottom = _round(dy_top), _round(dy_bottom)
            c_top = conf['tl'] + conf['tr']
            c_bottom = conf['bl'] + conf['br']
            dy_avg = (c_top * dy_top + c_bottom * dy_bottom) / (c_top + c_bottom + 1e-6)
            dy_top, dy_bottom = dy_avg - 0.5 * dH_exp, dy_avg + 0.5 * dH_exp
        return self._corner_shifts(dx_left, dx_right, dy_top, dy_bottom)


def _round(x: float) -> float:
    """Rounds half away from zero."""
    return float(np.sign(x) * np.floor(abs(x) + 0.5))


def epanechnikov_kernel(width: int, height: int) -> np.ndarray:
    """Epanechnikov kernel of size (height, width) with sum 1 as float32."""
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    rx, ry = max(0.5, (width - 1) * 0.5), max(0.5, (height - 1) * 0.5)
    dy = (np.arange(height)[:, None] - cy) / ry
    dx = (np.arange(width)[None, :] - cx) / rx
    k = np.maximum(0.0, 1.0 - (dx * dx + dy * dy))
    s = k.sum()
    if abs(s) > 1e-18:
        k = k / s
    return k.astype(np.float32)
