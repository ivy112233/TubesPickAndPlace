"""Bind the original V1.6 driver to the workstation's tube arm."""

from tube_sorting.common.hardware.can_binding import connect_bound, tube_transport
from .piper_hardware import PiperHardware as OriginalPiperHardware


class PiperHardware(OriginalPiperHardware):
    def __init__(self, channel: str, **kwargs) -> None:
        self.recorded_channel = channel
        self.can_transport = tube_transport(channel)
        super().__init__(channel=self.can_transport["channel"], **kwargs)

    def connect(self) -> None:
        connect_bound(super(), self.recorded_channel, self.can_transport)
