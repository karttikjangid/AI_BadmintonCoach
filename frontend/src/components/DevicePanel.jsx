import React, { useEffect, useRef } from "react";
import StatusBadge from "./StatusBadge.jsx";

// Skeleton bones: pairs of keypoint names to connect with a line
const SKELETON_BONES = [
  ["right_shoulder", "right_elbow"],
  ["right_elbow", "right_wrist"],
  ["nose", "right_shoulder"],
  ["right_shoulder", "right_hip"],
];

function drawSkeleton(canvas, keypoints) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!keypoints) return;

  // Map normalized [0,1] to canvas pixels
  const px = (kp) => [kp[0] * w, kp[1] * h];

  // Draw bones
  ctx.strokeStyle = "#00ff88";
  ctx.lineWidth = 2.5;
  ctx.lineCap = "round";
  for (const [a, b] of SKELETON_BONES) {
    if (keypoints[a] && keypoints[b]) {
      const [ax, ay] = px(keypoints[a]);
      const [bx, by] = px(keypoints[b]);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }
  }

  // Draw joints
  for (const kp of Object.values(keypoints)) {
    const [x, y] = px(kp);
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#00ff88";
    ctx.fill();
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

export default function DevicePanel({
  isLive,
  isConnecting,
  cameraActive,
  cameraError,
  sessionError,
  participants,
  videoRef,
  poseKeypoints,
  onStartSession,
  onStopSession,
  onStartCamera,
  onStopCamera,
}) {
  const canvasRef = useRef(null);

  // Resize canvas to match its CSS display size and redraw skeleton
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && canvas.width !== Math.round(rect.width)) {
      canvas.width = Math.round(rect.width);
      canvas.height = Math.round(rect.height);
    }
    drawSkeleton(canvas, poseKeypoints);
  }, [poseKeypoints]);

  return (
    <section className="record-panel" aria-label="Device Connection">
      <div className="record-panel-header">
        <h2 className="record-h2">Device Connection</h2>
        <StatusBadge
          state={isLive ? "live" : isConnecting ? "connecting" : "idle"}
        />
      </div>

      <div className="record-button-row">
        {!isLive ? (
          <button
            type="button"
            className="record-btn-primary"
            onClick={onStartSession}
            disabled={isConnecting}
          >
            {isConnecting ? "Connecting…" : "Start Session"}
          </button>
        ) : (
          <button type="button" className="record-btn-secondary" onClick={onStopSession}>
            End Session
          </button>
        )}

        {!isLive && !isConnecting && (
          <button
            type="button"
            className="record-btn-secondary"
            onClick={cameraActive ? onStopCamera : onStartCamera}
          >
            {cameraActive ? "Stop Preview" : "Preview Camera"}
          </button>
        )}
      </div>

      {(cameraError || sessionError) ? (
        <div className="record-inline-error" role="status" aria-live="polite">
          {cameraError || sessionError}
        </div>
      ) : null}

      {isLive && participants.length > 0 && (
        <div className="record-participant-row">
          <span className="record-muted">In call: </span>
          {participants.map((id) => (
            <span key={id} className="record-participant-tag">{id}</span>
          ))}
        </div>
      )}

      <div className="record-preview-title">Camera Preview</div>
      <div className="record-preview-box" style={{ position: "relative" }}>
        <video ref={videoRef} className="record-video" playsInline muted autoPlay />
        <canvas
          ref={canvasRef}
          className="record-pose-canvas"
          aria-hidden="true"
        />
        {!cameraActive ? (
          <div className="record-preview-overlay" aria-hidden="true">
            <div className="record-preview-text">Camera Preview</div>
          </div>
        ) : null}
      </div>
    </section>
  );
}
