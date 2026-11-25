"""Instrument-explicit times, with publisher TAI second-60 carry normalized."""
import datetime as dt
import functools
import re

import numpy as np
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False
TAI = re.compile(r'^(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)_TAI$')
UTC = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?$')


@functools.lru_cache(maxsize=50_000)
def observation(value, scale):
    if scale == 'tai':
        m = TAI.fullmatch(value)
        if not m or not 0 <= float(m[6]) <= 60:
            raise ValueError('unexpected publisher TAI timestamp')
        # TAI has no leap seconds. Publisher's rounded :60 is carried into
        # the next minute explicitly, rather than relying on ERFA warnings.
        base = dt.datetime(*map(int, m.groups()[:5]))
        normalized = (base + dt.timedelta(seconds=float(m[6]))).isoformat(timespec='microseconds')
    elif scale == 'utc' and UTC.fullmatch(value):
        normalized = value.rstrip('Z')
    else:
        raise ValueError('unexpected publisher UTC timestamp or time scale')
    t = Time(normalized, format='isot', scale=scale)
    t.precision = 6
    return int(np.rint(t.tai.to_value('unix_tai') * 1_000_000)), str(t.utc.isot) + 'Z'
