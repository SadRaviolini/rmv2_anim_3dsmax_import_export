"""Compatibility shim — canonical module lives in tw_formats.rmv2_format."""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import tw_formats.rmv2_format as _canonical  # noqa: E402

_sys.modules[__name__] = _canonical
