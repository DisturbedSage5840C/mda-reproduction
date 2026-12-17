"""Machine readings logged beside each training step."""

import ctypes
import sys

import torch


def thermal_state() -> int | None:
    """macOS thermal pressure: 0 nominal, 1 fair, 2 serious, 3 critical; None elsewhere.

    This is a pressure level, not a temperature. It needs no administrator rights.
    """
    if sys.platform != "darwin":
        return None
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    for function in (objc.objc_getClass, objc.sel_registerName):
        function.restype = ctypes.c_void_p
        function.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value or 0
    signature = (ctypes.c_void_p, ctypes.c_void_p)
    send_for_object = ctypes.CFUNCTYPE(ctypes.c_void_p, *signature)(address)
    send_for_integer = ctypes.CFUNCTYPE(ctypes.c_long, *signature)(address)
    info = send_for_object(objc.objc_getClass(b"NSProcessInfo"),
                           objc.sel_registerName(b"processInfo"))
    return send_for_integer(info, objc.sel_registerName(b"thermalState"))


def read_machine(device: str) -> dict:
    readings = {"thermal_state": thermal_state()}
    if device != "mps":
        return readings
    return {**readings,
            "mps_allocated_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_bytes": torch.mps.driver_allocated_memory()}
