"""Phase 6: Custom SDK event emitted by MotionAnalyzerProcessor when a stroke completes.

Stays in processors/ because perception fires it; the coaching subscription lives in
attach_agent() which is the SDK-designated boundary between perception and orchestration.
"""

from dataclasses import dataclass, field

from vision_agents.core.events import BaseEvent


@dataclass
class StrikeCompletedEvent(BaseEvent):
    """Fired once per completed badminton stroke.

    Carries the FSM peak_metrics snapshot and the RuleEngine classification so
    the coaching event-handler in attach_agent() can build the LLM prompt without
    touching processor internals.
    """

    type: str = field(default="badminton.strike_completed", init=False)
    peak_metrics: dict = field(default_factory=dict)
    classification: dict = field(default_factory=dict)
