"""System audio output, captured by WASAPI loopback on the default playback
device (this machine's PortAudio build lists no loopback inputs).  A thread
keeps the newest samples in a ring; latest(n) returns them as float32 (n, 2)."""
import ctypes
import threading
import time
from ctypes import POINTER, byref, c_float, c_int, c_uint32, c_uint64, c_void_p, cast

import comtypes
import numpy as np
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
CLSCTX_ALL = 23
E_RENDER, E_CONSOLE = 0, 0


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [("wFormatTag", ctypes.c_ushort), ("nChannels", ctypes.c_ushort),
                ("nSamplesPerSec", c_uint32), ("nAvgBytesPerSec", c_uint32),
                ("nBlockAlign", ctypes.c_ushort), ("wBitsPerSample", ctypes.c_ushort),
                ("cbSize", ctypes.c_ushort)]


class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer", (["out"], POINTER(c_void_p), "data"),
                  (["out"], POINTER(c_uint32), "frames"), (["out"], POINTER(c_uint32), "flags"),
                  (["out"], POINTER(c_uint64), "device_position"), (["out"], POINTER(c_uint64), "qpc_position")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "frames")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "frames")),
    ]


class IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize", (["in"], c_int, "share_mode"), (["in"], c_uint32, "flags"),
                  (["in"], ctypes.c_longlong, "buffer_duration"), (["in"], ctypes.c_longlong, "periodicity"),
                  (["in"], POINTER(WAVEFORMATEX), "format"), (["in"], POINTER(GUID), "session")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "frames")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(ctypes.c_longlong), "latency")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "frames")),
        COMMETHOD([], HRESULT, "IsFormatSupported", (["in"], c_int, "share_mode"),
                  (["in"], POINTER(WAVEFORMATEX), "format"), (["out"], POINTER(POINTER(WAVEFORMATEX)), "closest")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(POINTER(WAVEFORMATEX)), "format")),
        COMMETHOD([], HRESULT, "GetDevicePeriod", (["out"], POINTER(ctypes.c_longlong), "default"),
                  (["out"], POINTER(ctypes.c_longlong), "minimum")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], c_void_p, "handle")),
        COMMETHOD([], HRESULT, "GetService", (["in"], POINTER(GUID), "iid"), (["out"], POINTER(c_void_p), "service")),
    ]


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"), (["in"], c_uint32, "clsctx"),
                  (["in"], c_void_p, "params"), (["out"], POINTER(c_void_p), "interface")),
    ]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [
        COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "flow"), (["in"], c_uint32, "mask"),
                  (["out"], POINTER(c_void_p), "devices")),
        COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_int, "flow"), (["in"], c_int, "role"),
                  (["out"], POINTER(POINTER(IMMDevice)), "device")),
    ]


class Loopback:
    def __init__(self, seconds=2.0):
        self.rate = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._seconds = seconds
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(5.0)
        if self.error:
            raise self.error

    def _run(self):
        try:
            comtypes.CoInitialize()
            enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, CLSCTX_ALL)
            device = enum.GetDefaultAudioEndpoint(E_RENDER, E_CONSOLE)
            client = cast(device.Activate(byref(IAudioClient._iid_), CLSCTX_ALL, None),
                          POINTER(IAudioClient))
            fmt = client.GetMixFormat()
            w = fmt.contents
            if w.wBitsPerSample != 32:
                raise RuntimeError(f"mix format is {w.wBitsPerSample}-bit, expected 32-bit float")
            self.rate, self.channels = int(w.nSamplesPerSec), int(w.nChannels)
            client.Initialize(0, AUDCLNT_STREAMFLAGS_LOOPBACK, 2_000_000, 0, fmt, None)
            capture = cast(client.GetService(byref(IAudioCaptureClient._iid_)), POINTER(IAudioCaptureClient))
            self._ring = np.zeros((int(self.rate*self._seconds), 2), dtype=np.float32)
            self._head = 0
            client.Start()
        except Exception as exc:  # reported to the constructor
            self.error = exc
            self._ready.set()
            return
        self._ready.set()
        while True:
            n = capture.GetNextPacketSize()
            if n == 0:
                time.sleep(0.003)
                continue
            data, frames, flags, _, _ = capture.GetBuffer()
            if flags & AUDCLNT_BUFFERFLAGS_SILENT or not data:
                block = np.zeros((frames, 2), dtype=np.float32)
            else:
                raw = np.ctypeslib.as_array(cast(data, POINTER(c_float)), shape=(frames*self.channels,))
                block = raw.reshape(frames, self.channels)[:, :2].copy()
                if self.channels == 1:
                    block = np.repeat(block, 2, axis=1)
            capture.ReleaseBuffer(frames)
            with self._lock:
                size = len(self._ring)
                idx = (self._head + np.arange(frames)) % size
                self._ring[idx] = block
                self._head = (self._head + frames) % size

    def latest(self, n):
        with self._lock:
            idx = (self._head - n + np.arange(n)) % len(self._ring)
            return self._ring[idx].copy()
