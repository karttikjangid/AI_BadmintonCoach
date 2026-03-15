"""MotionAnalyzerProcessor — orchestrates the per-frame analysis pipeline.

Composes sub-modules (PoseAdapter, SmoothingBank, KinematicsModule,
MotionStateMachine, RuleEngine) and delegates to each in sequence.
"""

import logging
import time
import asyncio
from typing import Optional

import av
import numpy as np
import aiortc
from vision_agents.core.processors.base_processor import VideoProcessorPublisher
from vision_agents.core.utils.video_forwarder import VideoForwarder
from vision_agents.core.utils.video_track import QueuedVideoTrack
from vision_agents.plugins.ultralytics import YOLOPoseProcessor

from processors.pose_adapter import PoseAdapter, KEYPOINT_MAP, REQUIRED_KINEMATICS_KEYPOINTS
from processors.smoothing import SmoothingBank
from processors.kinematics import KinematicsModule
from processors.motion_state_machine import MotionStateMachine
from processors.rule_engine import RuleEngine

logger = logging.getLogger(__name__)


class MotionAnalyzerProcessor(VideoProcessorPublisher):
    """Custom processor that composes YOLO pose detection internally."""

    @property
    def name(self) -> str:
        return "motion_analyzer"

    def __init__(
        self,
        model_path: str = "yolo26n-pose.pt",
        device: str = "cpu",
        conf_threshold: float = 0.5,
        debug: bool = False,
    ):
        self.conf_threshold = conf_threshold
        self.debug = debug

        # SDK YOLO pose processor (composition)
        self._yolo_pose = YOLOPoseProcessor(
            model_path=model_path,
            conf_threshold=conf_threshold,
            device=device,
        )

        # Sub-modules
        self._pose_adapter = PoseAdapter(debug=debug)
        self._smoothing = SmoothingBank(tuple(KEYPOINT_MAP.keys()))
        self._kinematics = KinematicsModule()
        self._fsm = MotionStateMachine()
        self._rule_engine = RuleEngine()

        # Agent reference injected via attach_agent()
        self._agent = None

        # Video-publisher runtime state
        self._video_track = QueuedVideoTrack()
        self._video_forwarder: Optional[VideoForwarder] = None
        self._shutdown = False

        # Frame processing diagnostics
        self._frame_count = 0
        self._poses_detected = 0
        self._last_status_log = 0.0

        # Callbacks wired by agent_wiring.wire_coaching_pipeline()
        self.on_strike_completed_callback = None  # async (peak_metrics, classification)
        self.on_pose_update = None                 # async (smoothed_pose)

    # ------------------------------------------------------------------
    # SDK attach_agent hook
    # ------------------------------------------------------------------

    def attach_agent(self, agent) -> None:  # type: ignore[override]
        """SDK-designated injection point called by Agent.__init__ for each processor."""
        self._agent = agent
        from llm.agent_wiring import wire_coaching_pipeline
        wire_coaching_pipeline(agent, self)

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """Synchronous wrapper for local mode."""
        return asyncio.run(self._process_frame_async(frame))

    async def _process_frame_async(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """Run the full per-frame pipeline: pose → smooth → kinematics → FSM → classify."""
        now = time.perf_counter()

        annotated_frame, pose_payload = await self._yolo_pose.add_pose_to_ndarray(frame)

        # Acquisition
        raw_pose = self._pose_adapter.extract_right_arm(pose_payload)
        raw_pose = self._pose_adapter.reject_outlier_jumps(raw_pose)

        # Reset temporal modules if tracking is mostly lost
        if len(raw_pose) < 2:
            self._reset_temporal_state()

        # Signal processing
        smoothed_pose = self._smoothing.apply(raw_pose, now)

        # Geometry
        kinematics = self._kinematics.compute(smoothed_pose, now)

        # FSM + classification
        if kinematics is not None:
            fsm_result = self._fsm.update(kinematics, now)
        else:
            fsm_result = {
                "state": self._fsm.current_phase.name,
                "strike_completed": False,
                "peak_metrics": None,
            }

        classification: dict | None = None
        if fsm_result["strike_completed"] and fsm_result["peak_metrics"] is not None:
            classification = self._rule_engine.classify(fsm_result["peak_metrics"])

        # Emit coaching event
        if classification is not None:
            if self.on_strike_completed_callback is not None:
                # Primary path: direct callback — always reliable, no event bus required.
                asyncio.ensure_future(
                    self.on_strike_completed_callback(fsm_result["peak_metrics"], classification)
                )
            elif self._agent is not None:
                # Fallback path: SDK event bus (used when no callback is wired, e.g. legacy mode).
                from processors.events import StrikeCompletedEvent
                self._agent.events.send(
                    StrikeCompletedEvent(
                        peak_metrics=fsm_result["peak_metrics"],
                        classification=classification,
                    )
                )

        if self.debug:
            self._log_debug(raw_pose, smoothed_pose, kinematics, fsm_result, classification)

        return annotated_frame, {
            "smoothed_pose": smoothed_pose,
            "kinematics": kinematics,
            "fsm_state": fsm_result["state"],
            "classification": classification,
        }

    # ------------------------------------------------------------------
    # SDK video integration
    # ------------------------------------------------------------------

    async def process_video(
        self,
        track: aiortc.VideoStreamTrack,
        participant_id: Optional[str],
        shared_forwarder: Optional[VideoForwarder] = None,
    ) -> None:
        if self._video_forwarder is not None:
            await self._video_forwarder.remove_frame_handler(self._process_and_publish)

        self._video_forwarder = (
            shared_forwarder
            if shared_forwarder
            else VideoForwarder(
                track,
                max_buffer=30,
                fps=30,
                name="motion_analyzer_forwarder",
            )
        )
        self._video_forwarder.add_frame_handler(
            self._process_and_publish, fps=30.0, name="motion_analyzer"
        )

    async def _process_and_publish(self, frame: av.VideoFrame) -> None:
        if self._shutdown:
            return

        self._frame_count += 1
        if self._frame_count == 1:
            logger.info("First video frame received — motion analysis pipeline active.")
            # Notify the frontend that processing has started.
            if self._agent is not None:
                try:
                    await self._agent.send_custom_event({
                        "type": "coach_status",
                        "status": "processing",
                    })
                except Exception:
                    pass

        frame_array = frame.to_ndarray(format="rgb24")
        annotated_array, meta = await self._process_frame_async(frame_array)

        if meta.get("kinematics") is not None:
            self._poses_detected += 1

        # Throttled pose key-point event for frontend canvas overlay (~5 fps at 30 fps input).
        if self.on_pose_update is not None and self._frame_count % 6 == 0:
            sp = meta.get("smoothed_pose") or {}
            if sp:
                asyncio.ensure_future(self.on_pose_update(sp))

        # Periodic INFO-level summary (every ~30 seconds)
        now = time.perf_counter()
        if now - self._last_status_log >= 30.0:
            self._last_status_log = now
            logger.info(
                "Processed %d frames, %d with valid pose, FSM=%s",
                self._frame_count,
                self._poses_detected,
                meta.get("fsm_state", "?"),
            )

        output_frame = av.VideoFrame.from_ndarray(annotated_array, format="rgb24")
        await self._video_track.add_frame(output_frame)

    def publish_video_track(self):
        return self._video_track

    async def stop_processing(self) -> None:
        if self._video_forwarder is not None:
            await self._video_forwarder.remove_frame_handler(self._process_and_publish)

    async def close(self) -> None:
        self._shutdown = True
        await self.stop_processing()
        await self._yolo_pose.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reset_temporal_state(self) -> None:
        """Reset sub-modules when tracking quality is insufficient."""
        self._smoothing.reset()
        self._kinematics.reset()
        self._fsm.reset()
        self._pose_adapter.reset()

    def _log_debug(self, raw_pose, smoothed_pose, kinematics, fsm_result, classification) -> None:
        """Print debug diagnostics to logger."""
        if raw_pose:
            parts = []
            for kp_name in KEYPOINT_MAP:
                if kp_name not in raw_pose:
                    continue
                r = raw_pose[kp_name]
                label = kp_name.replace("right_", "R.").replace("_", " ").title()
                if kp_name in smoothed_pose:
                    s = smoothed_pose[kp_name]
                    parts.append(
                        f"{label}: ({r['x']}, {r['y']}) -> ({s['x']}, {s['y']}) [{r['conf']:.2f}]"
                    )
                else:
                    parts.append(f"{label}: ({r['x']}, {r['y']}) [raw] [{r['conf']:.2f}]")
            if parts:
                logger.debug(" | ".join(parts))

        if kinematics:
            logger.debug(
                "  Angles: Shoulder=%6.1fdeg  Elbow=%6.1fdeg  Wrist=%6.1fdeg"
                "  |  Vel: S=%+7.1f  E=%+7.1f  W=%+7.1f deg/s",
                kinematics["shoulder_angle"],
                kinematics["elbow_angle"],
                kinematics["wrist_angle"],
                kinematics["shoulder_velocity"],
                kinematics["elbow_velocity"],
                kinematics["wrist_velocity"],
            )
        elif smoothed_pose:
            missing = [
                kp_name
                for kp_name in REQUIRED_KINEMATICS_KEYPOINTS
                if kp_name not in smoothed_pose
            ]
            logger.debug("  Kinematics: waiting for keypoints=%s", missing)

        if fsm_result["state"] != "IDLE":
            logger.debug("  FSM: %s", fsm_result["state"])

        if classification is not None:
            logger.debug(
                "  >>> SHOT: %s  conf=%.2f  flags=%s",
                classification["classified_shot_type"],
                classification["confidence_score"],
                classification["biomechanical_flags"],
            )
