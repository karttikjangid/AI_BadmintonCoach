"""MotionAnalyzerProcessor -- Phase 4/5: Pose + Smoothing + Kinematics + FSM + Classification

Composes YOLO pose model internally to:
1. Run pose inference on each frame
2. Extract right-arm keypoints (shoulder, elbow, wrist)
3. Smooth coordinates via OneEuroFilter
4. Compute joint angles and angular velocities
5. Advance MotionStateMachine per frame
6. Classify completed strokes via RuleEngine
"""

import time
import asyncio
from typing import Any, Optional, cast

import av
import cv2
import numpy as np
import aiortc
from vision_agents.core.processors.base_processor import VideoProcessorPublisher
from vision_agents.core.utils.video_forwarder import VideoForwarder
from vision_agents.core.utils.video_track import QueuedVideoTrack
from vision_agents.plugins.ultralytics import YOLOPoseProcessor

from processors.kinematics import KinematicsModule
from processors.one_euro_filter import OneEuroFilter
from processors.motion_state_machine import MotionStateMachine
from processors.rule_engine import RuleEngine

# SDK-aligned keypoint indices (mirrored camera view)
KEYPOINT_MAP = {
    "right_shoulder": 5,
    "right_elbow": 7,
    "right_wrist": 9,
}
REQUIRED_KINEMATICS_KEYPOINTS = tuple(KEYPOINT_MAP.keys())

# Minimum confidence to consider a keypoint valid
MIN_KEYPOINT_CONF = 0.5

# Stability guards (Phase 3 hardening)
MAX_TRACKING_JUMP_PX = 180.0
MAX_PERSON_SWITCH_PX = 220.0


class MotionAnalyzerProcessor(VideoProcessorPublisher):
    """
    Custom processor that composes YOLO pose detection internally.

    For MVP: extracts right-arm keypoints and prints them.
    Later: will inherit from VideoProcessorPublisher for SDK integration.
    """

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

        # 6 filter instances: x,y for each of 3 keypoints
        self._filters: dict[str, dict[str, OneEuroFilter]] = {}
        for name in KEYPOINT_MAP:
            self._filters[name] = {
                "x": OneEuroFilter(min_cutoff=1.0, beta=0.007),
                "y": OneEuroFilter(min_cutoff=1.0, beta=0.007),
            }

        # Kinematics: angles + angular velocities (Phase 3)
        self._kinematics = KinematicsModule()

        # Phase 4: stroke-phase FSM
        self._fsm = MotionStateMachine()

        # Phase 5: deterministic shot classifier (stateless)
        self._rule_engine = RuleEngine()

        # Phase 6: Agent reference injected via attach_agent() — never set directly
        self._agent = None

        # Tracking state to keep person identity stable frame-to-frame
        self._prev_pose: dict[str, dict] = {}
        self._prev_shoulder_xy: tuple[float, float] | None = None

        # Agent/video-publisher runtime state
        self._video_track = QueuedVideoTrack()
        self._video_forwarder: Optional[VideoForwarder] = None
        self._shutdown = False

    # ------------------------------------------------------------------
    # Phase 6: SDK attach_agent hook
    # ------------------------------------------------------------------

    def attach_agent(self, agent) -> None:  # type: ignore[override]
        """SDK-designated injection point called by Agent.__init__ for each processor.

        Stores the agent reference and, when the LLM supports tool-calling, registers
        ``provide_coaching_feedback`` via the function_registry so Gemini can call it
        as a structured tool.  Also wires the StrikeCompletedEvent → coaching pipeline
        on the agent event bus.
        """
        self._agent = agent

        from processors.events import StrikeCompletedEvent
        from llm.coaching_tool import (
            COACHING_PARAMETERS_SCHEMA,
            build_coaching_payload,
            format_payload_as_prompt,
        )

        # Register the custom event type on the bus (no-op if not supported)
        if hasattr(agent, "events") and hasattr(agent.events, "register"):
            try:
                agent.events.register(StrikeCompletedEvent)
            except Exception:
                pass  # bus may auto-register on first send

        # Register SDK-native coaching tool if the LLM supports function_registry.
        # provide_coaching_feedback lives in llm/coaching_tool.py (LLM layer) per RULES.md §14.
        if hasattr(agent.llm, "function_registry"):
            registry = agent.llm.function_registry
            from llm.coaching_tool import provide_coaching_feedback

            try:
                # register() is a decorator factory: register(...)(fn) → fn
                registry.register(
                    name="provide_coaching_feedback",
                    description=(
                        "Deliver structured biomechanical coaching feedback for a "
                        "completed badminton stroke. Call this once per stroke analysis."
                    ),
                    parameters_schema=COACHING_PARAMETERS_SCHEMA,
                )(provide_coaching_feedback)
            except Exception:
                pass  # LLM doesn't support tool registration (e.g. LocalNoopLLM)

        # Subscribe the coaching handler on the event bus
        if hasattr(agent, "events") and hasattr(agent.events, "subscribe"):
            try:
                @agent.events.subscribe
                async def _on_strike_completed(event: StrikeCompletedEvent) -> None:  # noqa: WPS430
                    payload = build_coaching_payload(event.peak_metrics, event.classification)
                    prompt = format_payload_as_prompt(payload)
                    await agent.simple_response(prompt)
                    # Phase 7: push structured coaching JSON to Stream call participants.
                    # LocalNoopEdge.send_custom_event() is already a no-op — no guard needed.
                    await agent.send_custom_event({
                        "type": "badminton_coaching",
                        "shot_type": payload["shot_type"],
                        "confidence": payload["confidence"],
                        "flags": payload["biomechanical_flags"],
                        "follow_through_ok": payload["follow_through_ok"],
                    })
            except Exception:
                pass  # bus subscription not available

    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """Synchronous wrapper for local mode."""
        return asyncio.run(self._process_frame_async(frame))

    async def _process_frame_async(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Run pose detection on a single frame.

        Args:
            frame: BGR numpy array from cv2.VideoCapture

        Returns:
            (annotated_frame, pose_data) where pose_data contains
            right-arm keypoints if a person is detected.
        """
        # One timestamp per frame -- shared across all filters (context.md #2)
        now = time.perf_counter()

        annotated_frame, pose_payload = await self._yolo_pose.add_pose_to_ndarray(frame)

        # Acquisition: pure raw data (context.md #1)
        raw_pose = self._extract_right_arm(pose_payload)
        raw_pose = self._reject_outlier_jumps(raw_pose)

        # If tracking is mostly lost, reset temporal modules to avoid stale-state artifacts
        if len(raw_pose) < 2:
            self._reset_temporal_state()

        # Signal processing: smoothing applied separately
        smoothed_pose = self._apply_smoothing(raw_pose, now)

        # Geometry: angles + angular velocities (context.md #8)
        kinematics = self._kinematics.compute(smoothed_pose, now)

        # Phase 4: advance FSM; Phase 5: classify on strike completion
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

        # Phase 6: emit coaching event — fire-and-forget, zero latency impact
        if classification is not None and self._agent is not None:
            from processors.events import StrikeCompletedEvent
            self._agent.events.send(
                StrikeCompletedEvent(
                    peak_metrics=fsm_result["peak_metrics"],
                    classification=classification,
                )
            )

        if self.debug:
            if raw_pose:
                self._print_keypoints(raw_pose, smoothed_pose)
            if kinematics:
                self._print_kinematics(kinematics)
            elif smoothed_pose:
                missing = [
                    name
                    for name in REQUIRED_KINEMATICS_KEYPOINTS
                    if name not in smoothed_pose
                ]
                print(f"  Kinematics: waiting for keypoints={missing}")
            if fsm_result["state"] != "IDLE":
                print(f"  FSM: {fsm_result['state']}")
            if classification is not None:
                print(
                    f"  >>> SHOT: {classification['classified_shot_type']}"
                    f"  conf={classification['confidence_score']:.2f}"
                    f"  flags={classification['biomechanical_flags']}"
                )

        return annotated_frame, {
            "smoothed_pose": smoothed_pose,
            "kinematics": kinematics,
            "fsm_state": fsm_result["state"],
            "classification": classification,
        }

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
        frame_array = frame.to_ndarray(format="rgb24")
        annotated_array, _ = await self._process_frame_async(frame_array)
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

    def _reset_temporal_state(self) -> None:
        """Reset filters + kinematics + FSM when tracking quality is insufficient."""
        for per_joint in self._filters.values():
            per_joint["x"].reset()
            per_joint["y"].reset()
        self._kinematics.reset()
        self._fsm.reset()
        self._prev_pose = {}
        self._prev_shoulder_xy = None

    def _extract_right_arm(self, pose_source: Any) -> dict:
        """
        Extract right shoulder, elbow, wrist from SDK pose output.

        Expected SDK format (YOLOPoseProcessor):
            {
              "persons": [
                 {
                   "person_id": int,
                   "keypoints": [[x, y, conf], ...],
                   "confidence": float
                 },
                 ...
              ]
            }

        Returns:
            Dict with keypoint names -> [x, y, conf] or empty dict.
        """
        candidates: list[dict[str, dict]] = []

        # SDK payload path
        if isinstance(pose_source, dict) and "persons" in pose_source:
            for person in pose_source.get("persons", []):
                kpts = person.get("keypoints", [])
                arm_data = self._candidate_from_keypoints(kpts)
                if arm_data:
                    candidates.append(arm_data)

        # Backward-compatible fallback path (used by some local tests)
        elif hasattr(pose_source, "keypoints"):
            source_obj = cast(Any, pose_source)
            keypoints = source_obj.keypoints
            if keypoints is None:
                return {}
            if keypoints.data is not None and len(keypoints.data) > 0:
                for person_idx in range(len(keypoints.data)):
                    kpts = keypoints.data[person_idx].cpu().numpy()
                    arm_data = self._candidate_from_keypoints(kpts)
                    if arm_data:
                        candidates.append(arm_data)

        if not candidates:
            return {}

        # Keep person identity stable using shoulder proximity when available
        if self._prev_shoulder_xy is not None:
            px, py = self._prev_shoulder_xy
            best_candidate = None
            best_dist = float("inf")
            for candidate in candidates:
                shoulder = candidate.get("right_shoulder")
                if shoulder is None:
                    continue
                dx = shoulder["x"] - px
                dy = shoulder["y"] - py
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_candidate = candidate

            if best_candidate is not None and best_dist <= MAX_PERSON_SWITCH_PX:
                return best_candidate

        # Fallback: choose candidate with highest average confidence
        def score(candidate: dict) -> float:
            return sum(pt["conf"] for pt in candidate.values()) / len(candidate)

        return max(candidates, key=score)

    @staticmethod
    def _candidate_from_keypoints(kpts: Any) -> dict[str, dict]:
        arm_data: dict[str, dict] = {}
        for name, idx in KEYPOINT_MAP.items():
            if idx < len(kpts):
                x, y, conf = kpts[idx]
                if float(conf) >= MIN_KEYPOINT_CONF:
                    arm_data[name] = {
                        "x": round(float(x), 1),
                        "y": round(float(y), 1),
                        "conf": round(float(conf), 3),
                    }
        return arm_data

    def _reject_outlier_jumps(self, raw_pose: dict) -> dict:
        """
        Reject abrupt per-keypoint jumps that likely come from ID switches/noise.

        Raw acquisition remains pure in _extract_right_arm(); this method performs
        deterministic validation before smoothing.
        """
        if not raw_pose:
            return {}

        if not self._prev_pose:
            self._prev_pose = {k: v.copy() for k, v in raw_pose.items()}
            shoulder = raw_pose.get("right_shoulder")
            if shoulder:
                self._prev_shoulder_xy = (shoulder["x"], shoulder["y"])
            return raw_pose

        filtered = {}
        for name, coords in raw_pose.items():
            prev = self._prev_pose.get(name)
            if prev is None:
                filtered[name] = coords
                continue

            dx = coords["x"] - prev["x"]
            dy = coords["y"] - prev["y"]
            dist = (dx * dx + dy * dy) ** 0.5

            if dist <= MAX_TRACKING_JUMP_PX:
                filtered[name] = coords
            elif self.debug:
                print(
                    f"  Reject outlier: {name} jump={dist:.1f}px > {MAX_TRACKING_JUMP_PX:.1f}px"
                )

        # Update tracking state only from accepted points
        if filtered:
            self._prev_pose = {k: v.copy() for k, v in filtered.items()}
            shoulder = filtered.get("right_shoulder")
            if shoulder:
                self._prev_shoulder_xy = (shoulder["x"], shoulder["y"])

        return filtered

    def _apply_smoothing(self, raw_pose: dict, timestamp: float) -> dict:
        """
        Apply OneEuroFilter to raw keypoint coordinates.

        Args:
            raw_pose: Output from _extract_right_arm() -- raw coords only.
            timestamp: Shared per-frame timestamp (context.md #2).

        Returns:
            Dict with same structure, but x/y replaced with smoothed values.
            Keypoints missing from raw_pose are excluded (context.md #3).
        """
        smoothed = {}
        for name, coords in raw_pose.items():
            # Only smooth if this keypoint has valid filters
            if name not in self._filters:
                continue

            fx = self._filters[name]["x"]
            fy = self._filters[name]["y"]

            smoothed[name] = {
                "x": round(fx(coords["x"], timestamp), 1),
                "y": round(fy(coords["y"], timestamp), 1),
                "conf": coords["conf"],
            }

        return smoothed

    def _print_keypoints(self, raw: dict, smoothed: dict) -> None:
        """Print raw -> smoothed keypoints to console."""
        parts = []
        for name in KEYPOINT_MAP:
            if name not in raw:
                continue
            r = raw[name]
            label = name.replace("right_", "R.").replace("_", " ").title()
            if name in smoothed:
                s = smoothed[name]
                parts.append(
                    f"{label}: ({r['x']}, {r['y']}) -> ({s['x']}, {s['y']}) [{r['conf']:.2f}]"
                )
            else:
                parts.append(f"{label}: ({r['x']}, {r['y']}) [raw] [{r['conf']:.2f}]")

        if parts:
            print(" | ".join(parts))

    @staticmethod
    def _print_kinematics(kin: dict) -> None:
        """Print angles and velocities to console."""
        print(
            f"  Angles: Shoulder={kin['shoulder_angle']:6.1f}deg"
            f"  Elbow={kin['elbow_angle']:6.1f}deg"
            f"  Wrist={kin['wrist_angle']:6.1f}deg"
            f"  |  Vel: S={kin['shoulder_velocity']:+7.1f}"
            f"  E={kin['elbow_velocity']:+7.1f}"
            f"  W={kin['wrist_velocity']:+7.1f} deg/s"
        )

    def run_local_mode(self, camera_index: int = 0) -> None:
        """Temporary local execution mode (no Stream Edge)."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("ERROR: Cannot open webcam. Check /dev/video*")
            return

        window_name = "Badminton Coach - Pose"
        if self.debug:
            print("Webcam opened in DEBUG mode. Press 'q' to quit.")
        else:
            print("Webcam opened in QUIET mode. Press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("ERROR: Failed to read frame.")
                    break

                annotated, _ = self.process_frame(frame)
                cv2.imshow(window_name, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    pass
        finally:
            cap.release()
            cv2.destroyAllWindows()
