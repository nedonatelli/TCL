"""Read the data out of a Plotly HTML file and compare two such files.

Used by the regenerate-and-compare gates for the tutorial plots
(``tests/contract/test_tutorial_plots.py``) and the examples gallery
(``tests/contract/test_gallery_plots.py``): a committed plot must carry the
same data as a fresh run of the code that is supposed to produce it.
"""

import base64
import json
import re

import numpy as np


def _decode(value):
    if isinstance(value, dict) and "bdata" in value:
        a = np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
        shape = value.get("shape")
        if isinstance(shape, str):
            shape = [int(n) for n in shape.split(",")]
        return a.reshape(shape) if shape else a
    if isinstance(value, list) and value:
        try:
            return np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return value
    return value


def plotted(html):
    """(traces, layout) from a plot's HTML, with arrays decoded."""
    m = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*', html)
    if m is None:
        raise ValueError("no Plotly.newPlot call")
    decoder = json.JSONDecoder()
    traces, i = decoder.raw_decode(html, m.end())
    i = html.index(",", i) + 1
    while html[i].isspace():
        i += 1
    layout, _ = decoder.raw_decode(html, i)
    layout.pop("template", None)
    decoded = [{k: _decode(v) for k, v in trace.items()} for trace in traces]
    return decoded, layout


def _numeric(x):
    return isinstance(x, (int, float, np.ndarray)) and not isinstance(x, bool)


def _show(x):
    if isinstance(x, np.ndarray):
        return f"array{x.shape}"
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _compare(x, y, path, rtol, out):
    x, y = _decode(x), _decode(y)
    if isinstance(x, dict) and isinstance(y, dict):
        for key in sorted(set(x) | set(y)):
            if key not in x or key not in y:
                out.append(f"{path}.{key}: {_show(x.get(key))} -> {_show(y.get(key))}")
            else:
                _compare(x[key], y[key], f"{path}.{key}", rtol, out)
    elif _numeric(x) and _numeric(y):
        xf, yf = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if xf.shape != yf.shape:
            out.append(f"{path}: shape {xf.shape} -> {yf.shape}")
            return
        scale = max(1.0, float(np.nanmax(np.abs(xf), initial=0)))
        if not np.allclose(xf, yf, rtol=0, atol=rtol * scale, equal_nan=True):
            worst = float(np.nanmax(np.abs(xf - yf)))
            out.append(f"{path}: max |diff| {worst:.3g} vs scale {scale:.3g}")
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            _compare(a, b, f"{path}[{i}]", rtol, out)
    elif x != y:
        out.append(f"{path}: {_show(x)} -> {_show(y)}")


def differences(committed_html, fresh_html, rtol=1e-6):
    """Human-readable differences between two plots' data and layout.

    Every number, at any depth, is compared against the scale of the array
    it sits in (or its own magnitude): within ``rtol`` of the larger of 1
    and that scale. Platforms' BLAS and libm differ by more than an ulp
    after a hundred filter steps (Linux and macOS disagreed beyond 1e-9 of
    scale on the UKF error trace), while a fabricated or stale trace differs
    at order one. Strings must match exactly.
    """
    old, old_layout = plotted(committed_html)
    new, new_layout = plotted(fresh_html)
    out = []
    if len(old) != len(new):
        out.append(f"trace count {len(old)} -> {len(new)}")
    for i, (a, b) in enumerate(zip(old, new, strict=False)):
        _compare(a, b, f"trace {i} ({b.get('name')})", rtol, out)
    _compare(old_layout, new_layout, "layout", rtol, out)
    return out
