import { useCallback, useEffect, useRef, useState } from "react";
import { StreamVideoClient } from "@stream-io/video-react-sdk";
import { fetchStreamToken } from "../services/api.js";

export function useStreamSession(videoRef) {
  const streamClientRef = useRef(null);
  const streamCallRef = useRef(null);

  const [sessionState, setSessionState] = useState("idle"); // "idle" | "connecting" | "live" | "error"
  const [sessionError, setSessionError] = useState("");
  const [participants, setParticipants] = useState([]);
  const [coachingEvents, setCoachingEvents] = useState([]);
  const [coachProcessing, setCoachProcessing] = useState(false);
  const [poseKeypoints, setPoseKeypoints] = useState(null);

  const stopCamera = useCallback(() => {
    if (videoRef.current?.srcObject) {
      for (const t of videoRef.current.srcObject.getTracks()) t.stop();
      videoRef.current.srcObject = null;
    }
  }, [videoRef]);

  const stopSession = useCallback(async () => {
    try {
      if (streamCallRef.current) {
        await streamCallRef.current.camera.disable().catch(() => {});
        await streamCallRef.current.leave().catch(() => {});
        streamCallRef.current = null;
      }
      if (streamClientRef.current) {
        await streamClientRef.current.disconnectUser().catch(() => {});
        streamClientRef.current = null;
      }
    } catch (err) {
      console.warn("[Stream] cleanup error", err);
    }
    stopCamera();
    setSessionState("idle");
    setParticipants([]);
    setPoseKeypoints(null);
  }, [stopCamera]);

  const startSession = useCallback(async () => {
    setSessionState("connecting");
    setSessionError("");
    setCoachingEvents([]);
    setParticipants([]);
    setCoachProcessing(false);
    setPoseKeypoints(null);
    try {
      console.log("[Stream] Fetching token...");
      const cfg = await fetchStreamToken("player-1");

      // Create client WITHOUT user/token to avoid fire-and-forget connectUser
      // in the SDK constructor. Then explicitly await connectUser.
      console.log("[Stream] Creating client...");
      const client = new StreamVideoClient({ apiKey: cfg.api_key });

      console.log("[Stream] Connecting user '%s'...", cfg.user_id);
      await client.connectUser({ id: cfg.user_id, name: "Player" }, cfg.token);
      streamClientRef.current = client;

      console.log("[Stream] Creating call (type=%s, id=%s)...", cfg.call_type, cfg.call_id);
      const call = client.call(cfg.call_type, cfg.call_id);
      streamCallRef.current = call;

      call.on("call.session_participant_joined", (evt) => {
        const uid = evt.participant?.user?.id ?? "unknown";
        setParticipants((p) => Array.from(new Set([...p, uid])));
      });
      call.on("call.session_participant_left", (evt) => {
        const uid = evt.participant?.user?.id ?? "unknown";
        setParticipants((p) => p.filter((id) => id !== uid));
      });

      // Custom events from backend agent
      call.on("custom", (evt) => {
        const data = evt.custom ?? {};
        if (data.type === "badminton_coaching") {
          setCoachingEvents((prev) =>
            [{ ...data, ts: Date.now() }, ...prev].slice(0, 10)
          );
        } else if (data.type === "coach_status" && data.status === "processing") {
          setCoachProcessing(true);
        } else if (data.type === "pose_update" && data.keypoints) {
          setPoseKeypoints(data.keypoints);
        }
      });

      console.log("[Stream] Joining call...");
      await call.join({ create: true });

      // Publish camera so backend agent receives the video track
      console.log("[Stream] Enabling camera...");
      await call.camera.enable();
      const ms = call.camera.state.mediaStream;
      if (ms && videoRef.current) {
        videoRef.current.srcObject = ms;
        await videoRef.current.play().catch(() => {});
      }

      console.log("[Stream] Session live.");
      setSessionState("live");
    } catch (err) {
      console.error("[Stream] startSession error", err);
      setSessionError(`Failed to connect: ${err.message}`);
      setSessionState("error");
    }
  }, [videoRef]);

  // Cleanup on unmount
  useEffect(() => {
    return () => { stopSession(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return {
    streamCallRef,
    sessionState,
    sessionError,
    participants,
    coachingEvents,
    coachProcessing,
    poseKeypoints,
    startSession,
    stopSession,
  };
}
