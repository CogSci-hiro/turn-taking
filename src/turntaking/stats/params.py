from dataclasses import dataclass
from typing import Literal


StatsMethod = Literal["cluster", "tfce"]


@dataclass(frozen=True)
class TfceThresholdParams:
    start: float = 0.0
    step: float = 0.2
    h_power: float = 2.0
    e_power: float = 0.5
