"""Private weightmask functions the benchmarks call directly.

They are not part of the package API, so every such import goes through here:
a rename in ``weightmask`` breaks this one module instead of several scripts.
"""

from weightmask.mef import _resolve_max_workers as resolve_max_workers
from weightmask.streaks import _angular_distance_deg as angular_distance_deg
from weightmask.streaks import _component_geometry as component_geometry
from weightmask.streaks import _detect_streaks_houghpeaks as detect_streaks_houghpeaks
from weightmask.streaks import _drop_star_trail_family_components as drop_star_trail_family_components
from weightmask.streaks import _label_components as label_components

__all__ = [
    "angular_distance_deg",
    "component_geometry",
    "detect_streaks_houghpeaks",
    "drop_star_trail_family_components",
    "label_components",
    "resolve_max_workers",
]
