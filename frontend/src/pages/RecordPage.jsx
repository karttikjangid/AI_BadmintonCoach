import React, { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { StreamVideoClient } from "@stream-io/video-react-sdk";

import Navbar from "../components/Navbar.jsx";

const TOKEN_SERVER = import.meta.env.VITE_TOKEN_SERVER_URL || "/api";

export default function RecordPage() {
  const navigate = useNavigate();

  // Refs
  const videoRef = useRef(null);
  const streamClientRef = useRef(null);
  const streamCallRef = useRef(null);

  // Camera state
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");

  // Stream session: "idle" | "connecting" | "live" | "error"
  const [sessionState, setSessionState] = useState("idle");
  const [sessionError, setSessionError] = useState("");
  const [participants, setParticipants] = useState([]);

  // Coaching events from backend (most recent first, capped at 10)
  const [coachingEvents, setCoachingEvents] = useState([]);

  // ------------------------------------------------------------------
  // Camera helpers
  // ------------------------------------------------------------------

  const startCamera = useCallback(async () => {
    setCameraError("");
    try {
      // When a Stream call is live, mirror the track Stream already acquired.
      if (streamCallRef.current) {
        const ms = streamCallRef.current.camera.state.mediaStream;
        if (ms && videoRef.current) {
          videoRef.current.srcObject = ms;
          await videoRef.current.play().catch(() => {});
        }
        setCameraActive(true);
        return;
      }
      // Offline fallback: raw getUserMedia for local preview only.
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError("Camera access is not supported in this browser.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
      setCameraActive(true);
    } catch (err) {
      const name = err?.name;
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setCameraError("Camera permission denied. Please allow access and try again.");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setCameraError("No camera device found.");
      } else {
        setCameraError("Unable to start camera. Please try again.");
      }
      setCameraActive(false);
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (videoRef.current?.srcObject) {
      for (const t of videoRef.current.srcObject.getTracks()) t.stop();
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  // ------------------------------------------------------------------
  // Stream session
  // ------------------------------------------------------------------

  const startSession = useCallback(async () => {
    setSessionState("connecting");
    setSessionError("");
    setCoachingEvents([]);
    setParticipants([]);
    try {
      const res = await fetch(`${TOKEN_SERVER}/token?user_id=player-1`);
      if (!res.ok) {
        const body = await res.text().catch(() => "");
        console.error("[Stream] token server error →", res.status, body);
        throw new Error(`Token server responded ${res.status}: ${body}`);
      }
      const cfg = await res.json();
      console.log("[Stream] config →", { call_type: cfg.call_type, call_id: cfg.call_id });

      const client = new StreamVideoClient({
        apiKey: cfg.api_key,
        user: { id: cfg.user_id, name: "Player" },
        token: cfg.token,
      });
      streamClientRef.current = client;

      const call = client.call(cfg.call_type, cfg.call_id);
      streamCallRef.current = call;

      // Debug: participant tracking
      call.on("call.session_participant_joined", (evt) => {
        const uid = evt.participant?.user?.id ?? "unknown";
        console.log("[Stream] participant_joined →", uid);
        setParticipants((p) => Array.from(new Set([...p, uid])));
      });
      call.on("call.session_participant_left", (evt) => {
        const uid = evt.participant?.user?.id ?? "unknown";
        console.log("[Stream] participant_left →", uid);
        setParticipants((p) => p.filter((id) => id !== uid));
      });

      // Coaching events from backend agent.
      // Stream surfaces send_custom_event() payloads as the "custom" event type.
      call.on("custom", (evt) => {
        console.log("[Stream] custom event →", evt.custom);
        const data = evt.custom ?? {};
        if (data.type === "badminton_coaching") {
          setCoachingEvents((prev) =>
            [{ ...data, ts: Date.now() }, ...prev].slice(0, 10)
          );
        }
      });

      // Join (or create) the call — backend agent is already waiting on the same call_id.
      await call.join({ create: true });
      console.log("[Stream] joined call →", cfg.call_id);

      // Publish camera so backend agent's StreamEdge receives the video track.
      await call.camera.enable();
      const ms = call.camera.state.mediaStream;
      if (ms && videoRef.current) {
        videoRef.current.srcObject = ms;
        await videoRef.current.play().catch(() => {});
      }
      setCameraActive(true);
      setSessionState("live");
    } catch (err) {
      console.error("[Stream] startSession error →", err);
      setSessionError(`Failed to connect: ${err.message}`);
      setSessionState("error");
    }
  }, []);

  const stopSession = useCallback(async () => {
    console.log("[Stream] stopping session…");
    try {
      if (streamCallRef.current) {
        await streamCallRef.current.camera.disable().catch(() => {});
        await streamCallRef.current.leave();
        streamCallRef.current = null;
        console.log("[Stream] left call.");
      }
      if (streamClientRef.current) {
        await streamClientRef.current.disconnectUser();
        streamClientRef.current = null;
        console.log("[Stream] client disconnected.");
      }
    } catch (err) {
      console.warn("[Stream] cleanup error →", err);
    }
    stopCamera();
    setSessionState("idle");
    setParticipants([]);
  }, [stopCamera]);

  useEffect(() => {
    return () => {
      stopSession();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isLive = sessionState === "live";
  const isConnecting = sessionState === "connecting";

  return (
    <div style={styles.shell}>
      <Navbar />

      <main style={styles.main}>
        <header style={styles.pageHeader}>
          <div>
            <h1 style={styles.h1}>Recording</h1>
            <p style={styles.subtext}>
              {isLive
                ? `Live — agent watching. ${participants.length} participant(s) in call.`
                : "Start a session to connect the coaching agent and receive live feedback."}
            </p>
          </div>

          <button type="button" style={styles.back} onClick={() => navigate("/home")}>
            Back to Home
          </button>
        </header>

        <div style={styles.grid}>
          {/* LEFT: Device Connection */}
          <section style={styles.panel} aria-label="Device Connection">
            <div style={styles.panelHeader}>
              <h2 style={styles.h2}>Device Connection</h2>
              <span
                style={
                  isLive
                    ? styles.badgeLive
                    : isConnecting
                    ? styles.badgeConnecting
                    : styles.badgeIdle
                }
              >
                {isLive ? "● LIVE" : isConnecting ? "● Connecting…" : "○ Offline"}
              </span>
            </div>

            <div style={styles.buttonRow}>
              {!isLive ? (
                <button
                  type="button"
                  style={styles.primary}
                  onClick={startSession}
                  disabled={isConnecting}
                >
                  {isConnecting ? "Connecting…" : "Start Session"}
                </button>
              ) : (
                <button type="button" style={styles.secondary} onClick={stopSession}>
                  End Session
                </button>
              )}

              {!isLive && !isConnecting && (
                <button
                  type="button"
                  style={styles.secondary}
                  onClick={cameraActive ? stopCamera : startCamera}
                >
                  {cameraActive ? "Stop Preview" : "Preview Camera"}
                </button>
              )}
            </div>

            {(cameraError || sessionError) ? (
              <div style={styles.inlineError} role="status" aria-live="polite">
                {cameraError || sessionError}
              </div>
            ) : null}

            {isLive && participants.length > 0 && (
              <div style={styles.participantRow}>
                <span style={styles.muted}>In call: </span>
                {participants.map((id) => (
                  <span key={id} style={styles.participantTag}>{id}</span>
                ))}
              </div>
            )}

            <div style={styles.previewTitle}>Camera Preview</div>
            <div style={styles.previewBox}>
              <video ref={videoRef} style={styles.video} playsInline muted autoPlay />
              {!cameraActive ? (
                <div style={styles.previewOverlay} aria-hidden="true">
                  <div style={styles.previewText}>Camera Preview</div>
                </div>
              ) : null}
            </div>
          </section>

          {/* RIGHT: Live coaching or static guide */}
          <section style={styles.panel} aria-label="Live AI Coach Guidance">
            <div style={styles.panelHeader}>
              <h2 style={styles.h2}>Live AI Coach Guidance</h2>
              {isLive && (
                <span
                  style={
                    coachingEvents.length > 0
                      ? styles.badgeLive
                      : styles.badgeConnecting
                  }
                >
                  {coachingEvents.length > 0
                    ? `● ${coachingEvents.length} event${coachingEvents.length !== 1 ? "s" : ""}`
                    : "● Waiting\u2026"}
                </span>
              )}
            </div>

            {isLive ? (
              <div style={styles.coachingFeed}>
                {coachingEvents.length === 0 ? (
                  <div style={styles.coachingWaiting}>
                    Waiting for stroke detection\u2026 Raise your racket arm to begin.
                  </div>
                ) : (
                  coachingEvents.map((evt, i) => (
                    <CoachingCard key={evt.ts} event={evt} fresh={i === 0} />
                  ))
                )}
              </div>
            ) : (
              <div style={styles.guidanceCard}>
                <div style={styles.guidanceIntro}>
                  Keep it simple and consistent. These are generic coaching cues
                  until live analysis is integrated.
                </div>
                <div style={styles.guidanceGrid}>
                  <div>
                    <div style={styles.listTitle}>Do\u2019s</div>
                    <ul style={styles.ul}>
                      <li style={styles.li}>Stand side-on and keep your non-racket arm up.</li>
                      <li style={styles.li}>Prepare early: elbow up, shoulder relaxed.</li>
                      <li style={styles.li}>Accelerate through contact with a full follow-through.</li>
                    </ul>
                  </div>
                  <div>
                    <div style={styles.listTitle}>Don\u2019ts</div>
                    <ul style={styles.ul}>
                      <li style={styles.li}>Don\u2019t hit with a locked elbow or stiff wrist.</li>
                      <li style={styles.li}>Don\u2019t drop your shoulder before contact.</li>
                      <li style={styles.li}>Don\u2019t stop the swing immediately after impact.</li>
                    </ul>
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

// ---------------------------------------------------------------------------
// CoachingCard \u2014 renders one backend coaching event
// ---------------------------------------------------------------------------

function CoachingCard({ event, fresh }) {
  const pct = Math.round((event.confidence ?? 0) * 100);
  const flags = event.flags ?? [];
  const followOk = event.follow_through_ok !== false;
  const time = new Date(event.ts).toLocaleTimeString();
  const isSmash = event.shot_type === "SMASH";

  return (
    <div style={{ ...styles.coachingCard, ...(fresh ? styles.coachingCardFresh : {}) }}>
      <div style={styles.coachingCardHeader}>
        <span style={isSmash ? styles.shotSmash : styles.shotControlled}>
          {event.shot_type ?? "UNKNOWN"}
        </span>
        <span style={styles.coachingConf}>{pct}% confidence</span>
        <span style={styles.coachingTime}>{time}</span>
      </div>
      <div style={styles.coachingMeta}>
        Follow-through: {followOk ? "\u2713 complete" : "\u2717 short"}
      </div>
      {flags.length > 0 ? (
        <div style={styles.flagList}>
          {flags.map((f) => (
            <span key={f} style={styles.flagTag}>{f.replace(/_/g, " ")}</span>
          ))}
        </div>
      ) : (
        <div style={styles.coachingClean}>Clean execution \u2014 no issues.</div>
      )}
    </div>
  );
}

const styles = {
  shell: {
    minHeight: "100vh",
    background:
      "radial-gradient(1100px 520px at 12% 12%, rgba(124,58,237,0.16), transparent 55%), radial-gradient(900px 520px at 92% 10%, rgba(34,211,238,0.12), transparent 55%), linear-gradient(180deg, #070A12, #0B1020)",
    color: "rgba(255,255,255,0.92)",
    fontFamily:
      "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
  },
  main: {
    maxWidth: 1200,
    margin: "0 auto",
    padding: "22px 18px 34px",
    display: "grid",
    gap: 16,
  },
  pageHeader: {
    display: "flex",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: 14,
    flexWrap: "wrap",
  },
  h1: {
    margin: 0,
    fontSize: 18,
    fontWeight: 800,
    letterSpacing: 0.2,
  },
  subtext: {
    margin: "6px 0 0",
    color: "rgba(255,255,255,0.70)",
    lineHeight: 1.55,
    maxWidth: 820,
    fontSize: 13,
  },
  back: {
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px solid rgba(255,255,255,0.14)",
    background: "rgba(255,255,255,0.06)",
    color: "rgba(255,255,255,0.88)",
    cursor: "pointer",
    fontWeight: 650,
    whiteSpace: "nowrap",
  },
  grid: {
    display: "grid",
    gap: 16,
    gridTemplateColumns: "1fr",
  },
  panel: {
    borderRadius: 18,
    padding: 18,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(255,255,255,0.06)",
    boxShadow: "0 20px 60px rgba(0,0,0,0.32)",
    display: "grid",
    gap: 14,
  },
  panelHeader: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 10,
  },
  h2: {
    margin: 0,
    fontSize: 13,
    fontWeight: 800,
    color: "rgba(255,255,255,0.92)",
    letterSpacing: 0.3,
  },
  qrRow: {
    display: "grid",
    gap: 14,
    gridTemplateColumns: "132px 1fr",
    alignItems: "center",
  },
  qrBox: {
    width: 132,
    height: 132,
    borderRadius: 16,
    border: "1px dashed rgba(255,255,255,0.18)",
    background: "rgba(10,14,28,0.30)",
    display: "grid",
    placeItems: "center",
  },
  qrInner: {
    fontSize: 12,
    color: "rgba(255,255,255,0.70)",
    fontWeight: 750,
    letterSpacing: 0.3,
  },
  qrTextCol: {
    display: "grid",
    gap: 8,
    justifyItems: "start",
  },
  label: {
    fontSize: 14,
    fontWeight: 750,
    color: "rgba(255,255,255,0.92)",
  },
  muted: {
    fontSize: 13,
    lineHeight: 1.5,
    color: "rgba(255,255,255,0.66)",
    maxWidth: 520,
  },
  primary: {
    marginTop: 6,
    width: "min(420px, 100%)",
    padding: "14px 16px",
    borderRadius: 16,
    border: 0,
    cursor: "pointer",
    fontWeight: 800,
    color: "rgba(255,255,255,0.95)",
    background:
      "linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(34, 211, 238, 0.75))",
    boxShadow: "0 16px 40px rgba(124,58,237,0.22)",
  },
  buttonRow: {
    marginTop: 6,
    width: "min(520px, 100%)",
    display: "flex",
    gap: 10,
    flexWrap: "wrap",
    alignItems: "center",
  },
  secondary: {
    padding: "12px 14px",
    borderRadius: 16,
    border: "1px solid rgba(255,255,255,0.14)",
    background: "rgba(255,255,255,0.06)",
    color: "rgba(255,255,255,0.92)",
    cursor: "pointer",
    fontWeight: 800,
  },
  inlineError: {
    marginTop: 4,
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px solid rgba(251, 113, 133, 0.35)",
    background: "rgba(251, 113, 133, 0.08)",
    color: "rgba(255, 228, 230, 0.92)",
    fontSize: 12,
    lineHeight: 1.4,
    maxWidth: 520,
  },
  previewTitle: {
    fontSize: 12,
    fontWeight: 750,
    color: "rgba(255,255,255,0.74)",
    marginTop: 2,
  },
  previewBox: {
    borderRadius: 18,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(10,14,28,0.55)",
    height: 290,
    display: "grid",
    placeItems: "center",
    overflow: "hidden",
    position: "relative",
  },
  video: {
    width: "100%",
    height: "100%",
    objectFit: "cover",
    display: "block",
  },
  previewOverlay: {
    position: "absolute",
    inset: 0,
    display: "grid",
    placeItems: "center",
    pointerEvents: "none",
    background:
      "linear-gradient(180deg, rgba(7,10,18,0.20), rgba(7,10,18,0.50))",
  },
  guidanceCard: {
    borderRadius: 16,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(10,14,28,0.35)",
    padding: 16,
    display: "grid",
    gap: 12,
  },
  guidanceIntro: {
    fontSize: 13,
    color: "rgba(255,255,255,0.70)",
    lineHeight: 1.5,
  },
  guidanceGrid: {
    display: "grid",
    gap: 12,
    gridTemplateColumns: "1fr",
  },
  listTitle: {
    fontSize: 12,
    fontWeight: 850,
    letterSpacing: 0.3,
    marginBottom: 8,
    color: "rgba(255,255,255,0.90)",
  },
  ul: {
    margin: 0,
    paddingLeft: 18,
    display: "grid",
    gap: 8,
  },
  li: {
    fontSize: 13,
    lineHeight: 1.45,
    color: "rgba(255,255,255,0.72)",
  },
  // Session status badges
  badgeLive: {
    padding: "3px 8px",
    borderRadius: 8,
    background: "rgba(34,197,94,0.18)",
    border: "1px solid rgba(34,197,94,0.35)",
    color: "rgba(134,239,172,0.95)",
    fontSize: 11,
    fontWeight: 800,
    letterSpacing: 0.3,
  },
  badgeConnecting: {
    padding: "3px 8px",
    borderRadius: 8,
    background: "rgba(234,179,8,0.15)",
    border: "1px solid rgba(234,179,8,0.30)",
    color: "rgba(253,224,71,0.90)",
    fontSize: 11,
    fontWeight: 800,
    letterSpacing: 0.3,
  },
  badgeIdle: {
    padding: "3px 8px",
    borderRadius: 8,
    background: "rgba(255,255,255,0.06)",
    border: "1px solid rgba(255,255,255,0.12)",
    color: "rgba(255,255,255,0.45)",
    fontSize: 11,
    fontWeight: 800,
    letterSpacing: 0.3,
  },
  participantRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: 6,
    alignItems: "center",
    fontSize: 12,
  },
  participantTag: {
    padding: "2px 8px",
    borderRadius: 6,
    background: "rgba(124,58,237,0.18)",
    border: "1px solid rgba(124,58,237,0.30)",
    color: "rgba(196,181,253,0.90)",
    fontSize: 11,
    fontWeight: 700,
  },
  previewText: {
    fontSize: 13,
    color: "rgba(255,255,255,0.40)",
    fontWeight: 750,
    letterSpacing: 0.3,
  },
  // Live coaching feed
  coachingFeed: {
    display: "grid",
    gap: 10,
    overflowY: "auto",
    maxHeight: 480,
  },
  coachingWaiting: {
    padding: "24px 16px",
    borderRadius: 14,
    border: "1px dashed rgba(255,255,255,0.14)",
    background: "rgba(10,14,28,0.30)",
    color: "rgba(255,255,255,0.45)",
    fontSize: 13,
    lineHeight: 1.6,
    textAlign: "center",
    whiteSpace: "pre-line",
  },
  coachingCard: {
    borderRadius: 14,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(10,14,28,0.40)",
    padding: "12px 14px",
    display: "grid",
    gap: 8,
    transition: "border-color 0.4s",
  },
  coachingCardFresh: {
    borderColor: "rgba(34,197,94,0.40)",
    background: "rgba(34,197,94,0.06)",
  },
  coachingCardHeader: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    flexWrap: "wrap",
  },
  shotSmash: {
    padding: "2px 8px",
    borderRadius: 6,
    background: "rgba(239,68,68,0.18)",
    border: "1px solid rgba(239,68,68,0.35)",
    color: "rgba(252,165,165,0.95)",
    fontSize: 11,
    fontWeight: 850,
    letterSpacing: 0.5,
  },
  shotControlled: {
    padding: "2px 8px",
    borderRadius: 6,
    background: "rgba(59,130,246,0.18)",
    border: "1px solid rgba(59,130,246,0.35)",
    color: "rgba(147,197,253,0.95)",
    fontSize: 11,
    fontWeight: 850,
    letterSpacing: 0.5,
  },
  coachingConf: {
    fontSize: 11,
    color: "rgba(255,255,255,0.55)",
    fontWeight: 700,
  },
  coachingTime: {
    marginLeft: "auto",
    fontSize: 11,
    color: "rgba(255,255,255,0.35)",
    fontWeight: 600,
  },
  coachingMeta: {
    fontSize: 12,
    color: "rgba(255,255,255,0.65)",
    lineHeight: 1.4,
  },
  flagList: {
    display: "flex",
    flexWrap: "wrap",
    gap: 6,
  },
  flagTag: {
    padding: "2px 8px",
    borderRadius: 6,
    background: "rgba(234,179,8,0.14)",
    border: "1px solid rgba(234,179,8,0.28)",
    color: "rgba(253,224,71,0.88)",
    fontSize: 11,
    fontWeight: 700,
    textTransform: "capitalize",
  },
  coachingClean: {
    fontSize: 12,
    color: "rgba(134,239,172,0.75)",
    fontStyle: "italic",
  },
};

// Responsive tweaks
if (typeof window !== "undefined") {
  const mql = window.matchMedia("(min-width: 920px)");
  // Only used to set a sane default at load; no state/listeners needed.
  if (mql.matches) {
    styles.grid.gridTemplateColumns = "1.1fr 0.9fr";
    styles.guidanceGrid.gridTemplateColumns = "1fr 1fr";
    styles.previewBox.height = 360;
  }
}
