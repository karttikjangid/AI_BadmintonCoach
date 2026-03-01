import React from "react";
import StatusBadge from "./StatusBadge.jsx";

export default function DevicePanel({
  isLive,
  isConnecting,
  cameraActive,
  cameraError,
  sessionError,
  participants,
  videoRef,
  onStartSession,
  onStopSession,
  onStartCamera,
  onStopCamera,
}) {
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
      <div className="record-preview-box">
        <video ref={videoRef} className="record-video" playsInline muted autoPlay />
        {!cameraActive ? (
          <div className="record-preview-overlay" aria-hidden="true">
            <div className="record-preview-text">Camera Preview</div>
          </div>
        ) : null}
      </div>
    </section>
  );
}
