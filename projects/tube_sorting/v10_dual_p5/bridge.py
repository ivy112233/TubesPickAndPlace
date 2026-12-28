"""V10 bindings for an operator-owned workstation session. No session or device startup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ppo import dry
from ppo.policy_io import Reading, require
from v5_dual.policy import YAW as STATION_YAW

from .controller import Cycle, Prepared, prepare
from .fingerprint import identity
from .policy import YAW, Policy
from .preflight import nominal
from .survey import Survey

if TYPE_CHECKING:
    from v5_dual.station import Station


def bind_survey(rig, policy: Policy) -> Survey:
    """After the host validates both cameras, before OBS3 registration. No capture."""
    require(rig.obs3_first and rig.pair == rig.survey.pair, "OBS3 order mismatch")
    rig.survey = Survey(rig.survey, policy)
    return rig.survey


@dataclass(frozen=True)
class Handoff:
    """A checked plan tied to one survey and start. The owner retains all station interlocks."""

    cfg: dict
    survey: Survey
    start: Reading
    plan: Prepared
    preview: dict
    signature: dict

    @classmethod
    def prepare(cls, cfg, survey: Survey, start: Reading, profile: dict) -> Handoff:
        require(YAW == STATION_YAW, "V10 and station wrist grids differ")
        signature = identity()
        plan = prepare(cfg, survey, start, profile)
        preview = nominal(cfg, plan, start, survey.policy)
        return cls(cfg, survey, start, plan, preview, signature)

    def controller(self, io: Station, measured: Reading) -> Cycle:
        """Bind only. This library does not dispatch a cycle or authorize use of an archive."""
        require(
            io.rig.survey is self.survey
            and io.reg is self.plan.reg
            and io.profile is self.plan.profile,
            "Wrong station session",
        )
        require(io.press and not io.pick_only and not io.dry, "Expected monitored full-cycle I/O")
        dry.unchanged(
            (self.start.pose, self.start.q, self.start.width),
            (measured.pose, measured.q, measured.width),
        )
        require(identity() == self.signature, "Station source or policy changed")
        io.check()
        return Cycle(self.cfg, self.plan, measured, io, self.survey.policy)
