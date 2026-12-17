# -*- coding: utf-8 -*-
"""
Frame sources of the viewer: a live HTPA device over USB or UDP (HSPy),
or a recorded .h5 file.

A live source streams in a background thread. Every frame goes to its
recorder; latest() returns the newest frame for the display.
"""

import queue
import select
import socket
import threading
import time
from pathlib import Path

import h5py
import numpy as np

from viewer.recorder import Recorder

UDP_DISCOVERY_S = 3.0           # how long devices may take to answer the broadcast
FILE_FPS = 10.0                 # frame rate of a file without meta/FPS


class DeviceLost(Exception):
    """The device was unplugged or stopped sending frames."""


class _FrameTap:
    """
    write_buffer of the HSPy client thread: hands every frame to the
    recorder and keeps only the newest one for the display.
    """

    def __init__(self, recorder: Recorder):
        self.recorder = recorder
        self._item = None
        self._lock = threading.Lock()

    def put(self, item, timeout=None):
        if item.get('success'):
            self.recorder.add(item)
        with self._lock:
            if self._item is None or not self._item.get('device_lost'):
                self._item = item

    def get_nowait(self):
        with self._lock:
            item, self._item = self._item, None
        if item is None:
            raise queue.Empty
        return item


class LiveSource:
    """
    One HTPA device streaming pixel values in dK.

    Use open_usb() / open_udp() to create one, start() to start the stream
    and stop() to end it, which also closes an open recording.
    """

    def __init__(self, driver, make_client, name: str, record_dir: Path,
                 first_frame_s: float):
        self.driver = driver
        self.name = name
        self.first_frame_s = first_frame_s
        self.ArrayType = int(driver.ArrayType)
        self.width = int(driver.width)
        self.height = int(driver.height)
        dev_id = getattr(driver, 'DevID', -1)          # UDP only
        self.recorder = Recorder(self.ArrayType, name, record_dir,
                                 sensor_id=dev_id if isinstance(dev_id, int) and dev_id >= 0
                                 else None)
        self._thread = make_client(_FrameTap(self.recorder))
        self._started = False
        self._rate_ref = None           # (time, image_id) the rate is measured from
        self.frame_rate = None

    def start(self):
        if not self._started:
            self._thread.start()
            self._started = True

    def stop(self):
        """Stops the stream, saves an open recording, releases the device."""
        if self._started:
            self._thread.stop()
            self._thread.join(timeout=5)
            self._started = False
        self.recorder.close()
        if getattr(self.driver, 'is_open', True):
            self.driver.close()

    def latest(self):
        """
        Newest frame since the last call as {'image': (H, W) dK,
        'image_id': int}, None if none arrived. Raises DeviceLost once the
        device is gone.
        """
        try:
            item = self._thread.write_buffer.get_nowait()
        except queue.Empty:
            return None
        if item.get('device_lost'):
            raise DeviceLost(f'Device {self.name} lost')
        if not item.get('success'):
            return None
        self._update_rate(item['image_id'])
        image = np.asarray(item['frame']).reshape(self.height, self.width)
        return {'image': image, 'image_id': item['image_id']}

    def _update_rate(self, image_id: int):
        """Frames per second of the device, averaged over about 2 s."""
        now = time.monotonic()
        if self._rate_ref is None:
            self._rate_ref = (now, image_id)
            return
        t0, id0 = self._rate_ref
        if now - t0 >= 2.0:
            self.frame_rate = (image_id - id0) / (now - t0)
            self._rate_ref = (now, image_id)


def open_usb(serial: str, record_dir: Path) -> LiveSource:
    """Device with this USB serial number, or the first one found (serial None)."""
    from hspy.drivers.usb import USB_HTPA
    from hspy.ipc.threads import USB_Client

    if not serial:
        serials = USB_HTPA.find_all_devices()
        if not serials:
            raise RuntimeError('No HTPA USB device found')
        serial = serials[0]
        time.sleep(USB_HTPA.RELEASE_DELAY_S)    # Windows needs time after the search
    driver = USB_HTPA(serial_number=serial, auto_init=True)
    return LiveSource(driver,
                      lambda tap: USB_Client(usb_driver=driver, write_buffer=tap,
                                             stream_cmd=b'K'),
                      name=serial, record_dir=record_dir, first_frame_s=5.0)


def find_udp_devices(timeout: float = UDP_DISCOVERY_S) -> list:
    """
    HTPA devices answering a broadcast on any network adapter, as dicts
    with 'ip', 'dev_id' and 'array_type'.
    """
    from hspy.drivers.udp.drivers import HTPA_UDPReader

    reader = HTPA_UDPReader()
    try:
        addresses = {a for a in socket.gethostbyname_ex(socket.gethostname())[2]
                     if not a.startswith('127.')}
    except OSError:
        addresses = set()
    socks = []
    for address in addresses or {''}:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.bind((address, 0))     # the broadcast leaves through this adapter
            sock.sendto(reader._call_message, ('255.255.255.255', reader._port))
        except OSError:
            sock.close()
            continue
        sock.setblocking(False)
        socks.append(sock)

    devices = {}
    deadline = time.monotonic() + timeout
    try:
        while socks and (left := deadline - time.monotonic()) > 0:
            ready, _, _ = select.select(socks, [], [], left)
            for sock in ready:
                try:
                    data, _ = sock.recvfrom(2048)
                except OSError:
                    continue
                if not data.startswith(b'HTPA series responsed!'):
                    continue
                info = reader._callstring_to_information(data)
                dev_id = int(info.index[0])
                devices[dev_id] = {'ip': str(info.loc[dev_id, 'IP']), 'dev_id': dev_id,
                                   'array_type': int(info.loc[dev_id, 'Arraytype'])}
    finally:
        for sock in socks:
            sock.close()
    return sorted(devices.values(), key=lambda d: d['dev_id'])


def open_udp(ip: str, record_dir: Path) -> LiveSource:
    """
    Device with this IP; without an IP the only device that answers a
    broadcast. Several answering devices are listed in the error.
    """
    from hspy.drivers.udp.drivers import UDP_HTPA
    from hspy.ipc.threads import UDP_Client

    array_type = None
    if not ip:
        devices = find_udp_devices()
        if not devices:
            raise RuntimeError('No HTPA device answered the broadcast')
        if len(devices) > 1:
            listed = '\n'.join(f'  {d["ip"]}  DevID {d["dev_id"]}  ArrayType '
                               f'{d["array_type"]}' for d in devices)
            raise RuntimeError(f'Several HTPA devices answered, choose one with '
                               f'--udp IP:\n{listed}')
        ip, array_type = devices[0]['ip'], devices[0]['array_type']
    driver = UDP_HTPA(IP=ip, ArrayType=array_type, stream_cmd=b'K')
    return LiveSource(driver,
                      lambda tap: UDP_Client(udp_driver=driver, write_buffer=tap,
                                             stream_cmd=b'K'),
                      name=ip, record_dir=record_dir, first_frame_s=20.0)


class FileSource:
    """Frames of a recorded .h5 file (dataset 'frames', dK)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.name = self.path.name
        self._file = h5py.File(self.path, 'r')
        self._frames = self._file['frames']
        self.n_frames, self.height, self.width = self._frames.shape
        self.ArrayType = int(self._file.attrs['array_type']) \
            if 'array_type' in self._file.attrs else None
        meta = self._file['meta'].attrs if 'meta' in self._file else {}
        self.fps = float(meta['FPS']) if 'FPS' in meta and meta['FPS'] > 0 else FILE_FPS

    def frame(self, i: int) -> np.ndarray:
        return self._frames[i]

    def close(self):
        self._file.close()
