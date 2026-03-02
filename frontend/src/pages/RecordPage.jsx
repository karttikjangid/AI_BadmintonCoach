import React, { useRef } from "react";
import { useNavigate } from "react-router-dom";

import Navbar from "../components/Navbar.jsx";
import DevicePanel from "../components/DevicePanel.jsx";
import CoachingPanel from "../components/CoachingPanel.jsx";
import { useCamera } from "../hooks/useCamera.js";
import { useStreamSession } from "../hooks/useStreamSession.js";

import "../styles/record.css";
import "../styles/components.css";

export default function RecordPage() {
  const navigate = useNavigate();
  const videoRef = useRef(null);

  const {
    streamCallRef,
    sessionState,
    sessionError,
    participants,
    coachingEvents,
    coachProcessing,
    poseKeypoints,
    startSession,
    stopSession,
  } = useStreamSession(videoRef);

  const { cameraActive, cameraError, startCamera, stopCamera } = useCamera(
    videoRef,
    streamCallRef
  );

  const isLive = sessionState === "live";
  const isConnecting = sessionState === "connecting";

  return (
    <div className="record-shell">
      <Navbar />

      <main className="record-main">
        <header className="record-page-header">
          <div>
            <h1 className="record-h1">Recording</h1>
            <p className="record-subtext">
              {isLive
                ? `Live — agent watching. ${participants.length} participant(s) in call.`
                : "Start a session to connect the coaching agent and receive live feedback."}
            </p>
          </div>

          <button type="button" className="record-back" onClick={() => navigate("/home")}>
            Back to Home
          </button>
        </header>

        <div className="record-grid">
          <DevicePanel
            isLive={isLive}
            isConnecting={isConnecting}
            cameraActive={cameraActive}
            cameraError={cameraError}
            sessionError={sessionError}
            participants={participants}
            videoRef={videoRef}
            poseKeypoints={poseKeypoints}
            onStartSession={startSession}
            onStopSession={stopSession}
            onStartCamera={startCamera}
            onStopCamera={stopCamera}
          />

          <CoachingPanel isLive={isLive} coachingEvents={coachingEvents} participants={participants} coachProcessing={coachProcessing} />
        </div>
      </main>
    </div>
  );
}
