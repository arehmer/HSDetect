# -*- coding: utf-8 -*-
"""
Records the frames of a live device into .h5: frames (N, H, W) uint16 dK,
frame_index, aux/<group>, meta and file attributes.

One file per video. start() and stop() may alternate, every part is
appended to the same file <date>_<time>.h5; save() closes it. A new video can begin with
BACKGROUND_FRAMES background frames, which end on their own with a tone.
"""

import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from hspy.drivers._frame import AUX_FROM_DATACOLS     # aux/<name> -> frame dict key

BACKGROUND_FRAMES = 30
BEEP = (1000, 400)              # Hz, ms
GROW = 256                      # datasets grow by this many frames


def beep():
    """Tone without blocking the caller (Windows only, else nothing)."""
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=winsound.Beep, args=BEEP, daemon=True).start()


class _H5Writer:
    """One .h5 file, written frame by frame as <path>.part."""

    def __init__(self, path: Path, attrs: dict):
        self.path, self.n = path, 0
        self.part = path.with_name(path.name + '.part')
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = h5py.File(self.part, 'w')
        for key, value in attrs.items():
            self.f.attrs[key] = value
        self.datasets = None            # created with the first frame

    def _create(self, data: dict):
        self.datasets = {}
        for name, values in data.items():
            chunks = (1 if name == 'frames' else 64, *values.shape)
            self.datasets[name] = self.f.create_dataset(
                name, shape=(0, *values.shape), maxshape=(None, *values.shape),
                dtype='u2', chunks=chunks, compression='gzip', shuffle=True)
        frames = self.datasets['frames']
        frames.attrs['units'] = 'dK'
        frames.attrs['CLASS'] = np.bytes_('IMAGE')
        frames.attrs['IMAGE_VERSION'] = np.bytes_('1.2')
        frames.attrs['IMAGE_SUBCLASS'] = np.bytes_('IMAGE_GRAYSCALE')

    def write(self, data: dict):
        """One frame: dataset name -> uint16 array."""
        if self.datasets is None:
            self._create(data)
        if set(data) != set(self.datasets):
            raise ValueError(f'frame has {sorted(data)}, file has {sorted(self.datasets)}')
        if self.n == len(self.datasets['frames']):
            for d in self.datasets.values():
                d.resize(self.n + GROW, axis=0)
        for name, values in data.items():
            self.datasets[name][self.n] = values
        self.n += 1

    def close(self, keep: bool, meta: dict = None):
        """Trims and renames the file, or deletes it."""
        try:
            if keep:
                for d in (self.datasets or {}).values():
                    d.resize(self.n, axis=0)
                self.f.create_dataset('frame_index', data=np.arange(self.n, dtype=np.int64))
                group = self.f.create_group('meta')
                for key, value in (meta or {}).items():
                    group.attrs[key] = value
                self.f.attrs['n_frames'] = self.n
                self.f.attrs['sequence'] = self.path.stem
            self.f.close()
        except Exception:
            keep = False
            raise
        finally:
            if keep:
                self.part.replace(self.path)
            else:
                try:
                    self.f.close()
                except Exception:
                    pass
                self.part.unlink(missing_ok=True)


class Recorder:
    """
    Records the frames of one device, one video at a time. The GUI calls
    start(), stop() and save(); add() gets every frame from the acquisition
    thread.

    States: idle (no file open), waiting (delay before a part), background,
    recording, paused (file open between parts).
    """

    def __init__(self, array_type: int, tag: str, folder: Path, sensor_id: int = None):
        self.array_type = int(array_type)
        self.sensor_id = sensor_id      # meta/SensorID, e.g. the DevID of a UDP device
        self.tag = re.sub(r'[^\w.-]', '_', str(tag))
        self.folder = Path(folder)
        self._lock = threading.Lock()
        self.state = 'idle'
        self.error = None
        self.saved = None               # path and frames of the last saved file
        self._file = None
        self._next = None               # state after waiting
        self._back = None               # state a stop during waiting returns to
        self._t = None                  # end of the delay, then start of the part
        self._n_background = 0
        self._t_last = None             # time of the previous frame of the part
        self._duration = 0.0            # recorded time of the finished parts [s]
        self._n_part = 0                # frames of the running or last part
        self._intervals = []            # between consecutive frames of a part [s]

    # ------------------------------ GUI side ------------------------------

    def start(self, delay: float = 0.0, background: bool = False):
        """Next part after delay s; background only for a new video."""
        with self._lock:
            if self.state not in ('idle', 'paused'):
                raise RuntimeError(f'cannot start while {self.state}')
            if background and self.state != 'idle':
                raise RuntimeError('background only at the start of a video')
            self._back = self.state
            self._next = 'background' if background else 'recording'
            self._t = time.monotonic() + max(0.0, float(delay))
            self.error = None
            self.state = 'waiting'

    def stop(self):
        """Ends the part, the file stays open. Stopping the background
        discards the video; stopping during the delay cancels it."""
        with self._lock:
            if self.state == 'waiting':
                self.state = self._back
            elif self.state == 'recording':
                self._end_part()
                self.state = 'paused'
            elif self.state == 'background':
                self._close(keep=False)

    def save(self):
        """Closes the file of the video."""
        with self._lock:
            if self.state == 'background':
                raise RuntimeError('cannot save during the background')
            if self._file is not None:
                self._end_part()
                self._close(keep=True)
            self.state = 'idle'

    def close(self):
        """On exit: saves an open video unless only its background was running."""
        with self._lock:
            if self._file is not None:
                keep = self.state != 'background'
                self._end_part()
                self._close(keep=keep)
            self.state = 'idle'

    @property
    def has_file(self) -> bool:
        return self._file is not None

    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            return {'state': self.state, 'next': self._next,
                    'remaining': max(0.0, self._t - now) if self.state == 'waiting' else 0.0,
                    'elapsed': now - self._t if self.state == 'recording' else 0.0,
                    'n_frames': self._file.n if self._file is not None else 0,
                    'n_part': self._n_part,
                    'seconds': self._duration + (now - self._t if self.state in
                                                 ('background', 'recording') else 0.0),
                    'n_background': self._n_background,
                    'path': self._file.path if self._file is not None else None,
                    'saved': self.saved, 'error': self.error}

    # --------------------------- acquisition side -------------------------

    def add(self, item: dict):
        """One frame dictionary of HSPy (frame in dK) from the acquisition thread."""
        if self.state not in ('waiting', 'background', 'recording'):
            return                      # cheap check without the lock
        now = time.monotonic()
        with self._lock:
            if self.state == 'waiting' and now >= self._t:
                self._begin(now)
            if self.state not in ('background', 'recording'):
                return
            try:
                self._file.write(self._data(item))
                self._n_part += 1
            except Exception as e:
                self.error = repr(e)
                self._close(keep=self._file.n > 0)
                return
            t = item.get('t_mono', now)
            if self._t_last is not None:
                self._intervals.append(t - self._t_last)
            self._t_last = t
            if self.state == 'background':
                self._n_background += 1
                if self._n_background >= BACKGROUND_FRAMES:
                    self._end_part(now)
                    self.state = 'paused'
                    beep()

    # ------------------------------ internals -----------------------------

    def _data(self, item: dict) -> dict:
        """Datasets of one frame, as uint16."""
        if item.get('frame_unit') != 'dK':
            raise ValueError(f'frame in {item.get("frame_unit")}, not dK')
        data = {'frames': np.asarray(item['frame']).reshape(item['shape'])}
        for name, key in AUX_FROM_DATACOLS.items():
            values = np.atleast_1d(np.asarray(item.get(key, []), dtype=float))
            if values.size and np.isfinite(values).all():
                data[f'aux/{name}'] = values
        return {name: np.clip(np.rint(values), 0, 65535).astype('<u2')
                for name, values in data.items()}

    def _begin(self, now: float):
        """Opens the file of a new video, starts the part."""
        if self._file is None:
            stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            try:
                self._file = _H5Writer(self._free_path(stamp), {
                    'header': f'ARRAYTYPE={self.array_type}T=YProtocolType=0(deciK)',
                    'array_type': self.array_type,
                    'source_file': f'live {self.tag}',
                    'created': datetime.now(timezone.utc).isoformat()})
            except Exception as e:
                self.error = repr(e)
                self.state = 'idle'
                return
            self._n_background = 0
            self._intervals = []
            self._duration = 0.0
        self._t = now
        self._t_last = None
        self._n_part = 0
        self.state = self._next

    def _end_part(self, now: float = None):
        """Adds the time of the running part (background or recording) to the duration."""
        if self.state in ('background', 'recording'):
            self._duration += (time.monotonic() if now is None else now) - self._t

    def _free_path(self, stem: str) -> Path:
        """folder/<stem>.h5, with _2, _3, ... if that exists."""
        path, k = self.folder / f'{stem}.h5', 1
        while path.exists():
            k += 1
            path = self.folder / f'{stem}_{k}.h5'
        return path

    def _meta(self) -> dict:
        from hspy.tparray import ArrayTypes, TPArray

        tparray = TPArray(ArrayType=self.array_type)
        meta = {'ArrayType': self.array_type, 'Width': int(tparray.width),
                'Height': int(tparray.height),
                'RecDate': datetime.now().strftime('%Y.%m.%d')}
        names = [n for n, a in ArrayTypes.items() if a == self.array_type]
        if names:
            meta['SensorType'] = names[0]       # sensor only, the lens is unknown
        if self.sensor_id is not None:
            meta['SensorID'] = int(self.sensor_id)
        if self._intervals:
            meta['FPS'] = round(1.0 / float(np.median(self._intervals)), 1)
        return meta

    def _close(self, keep: bool):
        writer, self._file = self._file, None
        self.state = 'idle'
        keep = keep and writer.n > 0
        try:
            if keep:
                writer.f.attrs['height'], writer.f.attrs['width'] = \
                    writer.datasets['frames'].shape[1:]
            writer.close(keep, self._meta() if keep else None)
            if keep:
                self.saved = (writer.path, writer.n)
        except Exception as e:
            self.error = repr(e)
