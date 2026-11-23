"""Airline passenger satisfaction: traceable deep-learning design process.

Modules: config, data, specs, models, training, tracking, diagnostics,
plotting, reporting. Import what you need explicitly, e.g.
``from satisfaction.data import load_dev_splits``.
"""

import os as _os

# Silence TensorFlow C++ info/warning logs (CPU feature notices, GPU probing).
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
