"""Live quality color and the short label next to the number.

Only quality 0 uses green. Values such as 25, 26, 51, 54, 55, and 80 use
orange. Quality 200 uses gray. The words stay with the firmware report
(no noise / noisy / off skin) and do not describe the headset as worn well.
"""

from __future__ import annotations

from dataclasses import dataclass

GREEN = "#1b8a4a"
ORANGE = "#ef6c00"
GRAY = "#78909c"
IDLE = "#90a4ae"

BG_GREEN = "#e7f6ee"
BG_ORANGE = "#fff4e8"
BG_GRAY = "#eceff1"
BG_IDLE = "#f4f7f8"

LEGEND = "只有 0 显示为绿色，表示固件报告无噪声。其他数值是有噪声。200 是未贴合。"


@dataclass(frozen=True)
class QualityAppearance:
    quality: int | None
    color: str
    label: str
    background: str


def quality_appearance(quality: int | None) -> QualityAppearance:
    if quality is None:
        return QualityAppearance(None, IDLE, "等待质量", BG_IDLE)
    value = int(quality)
    if value == 0:
        return QualityAppearance(0, GREEN, "无噪声", BG_GREEN)
    if value == 200:
        return QualityAppearance(200, GRAY, "未贴合", BG_GRAY)
    return QualityAppearance(value, ORANGE, "有噪声", BG_ORANGE)
