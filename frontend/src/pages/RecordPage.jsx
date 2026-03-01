import React, { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import Navbar from "../components/Navbar.jsx";
import "./RecordPage.css";

export default function RecordPage() {
  const navigate = useNavigate();

  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");

  async function startCamera() {
    setCameraError("");

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError("Camera access is not supported in this browser.");
        return;
      }

      if (!streamRef.current) {
        streamRef.current = await navigator.mediaDevices.getUserMedia({
          video: true,
        });
      }

      if (videoRef.current) {
        videoRef.current.srcObject = streamRef.current;
        await videoRef.current.play();
      }

      setCameraActive(true);
    } catch (err) {
      const name = err?.name;
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setCameraError(
          "Camera permission denied. Please allow access and try again."
        );
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setCameraError("No camera device found.");
      } else {
        setCameraError("Unable to start camera. Please try again.");
      }
      setCameraActive(false);
    }
  }

  function stopCamera() {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setCameraActive(false);
  }

  useEffect(() => {
    return () => {
      stopCamera();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="recordShell">
      <Navbar />

      <main className="recordMain">
        <header className="recordHeader">
          <div>
            <h1 className="recordH1">Recording</h1>
            <p className="recordSubtext">
              Connect a camera source and follow the live guidance. (No real camera
              connection yet.)
            </p>
          </div>

          <button type="button" className="recordBack" onClick={() => navigate("/home")}>
            Back to Home
          </button>
        </header>

        <div className="recordGrid">
          {/* LEFT: Device Connection */}
          <section className="recordPanel" aria-label="Device Connection">
            <div className="recordPanelHeader">
              <h2 className="recordH2">Device Connection</h2>
            </div>

            <div className="qrRow">
              <div className="qrBox" aria-hidden="true">
                <div className="qrInner">QR Code</div>
              </div>

              <div className="qrTextCol">
                <div className="label">Scan to connect external device camera</div>
                <div className="muted">
                  Use your phone camera for a better angle, or fall back to this
                  device.
                </div>

                <div className="buttonRow">
                  <button type="button" className="primary" onClick={startCamera}>
                    {cameraActive ? "Camera Active" : "Use This Device Camera"}
                  </button>

                  {cameraActive ? (
                    <button type="button" className="secondary" onClick={stopCamera}>
                      Stop
                    </button>
                  ) : null}
                </div>

                {cameraError ? (
                  <div className="inlineError" role="status" aria-live="polite">
                    {cameraError}
                  </div>
                ) : null}
              </div>
            </div>

            <div className="previewTitle">Camera Preview</div>
            <div className="previewBox">
              <video
                ref={videoRef}
                className="video"
                playsInline
                muted
                autoPlay
              />

              {!cameraActive ? (
                <div className="previewOverlay" aria-hidden="true">
                  <div className="previewText">Camera Preview</div>
                </div>
              ) : null}
            </div>
          </section>

          {/* RIGHT: Guidance */}
          <section className="recordPanel" aria-label="Live AI Coach Guidance">
            <div className="recordPanelHeader">
              <h2 className="recordH2">Live AI Coach Guidance</h2>
            </div>

            <div className="guidanceCard">
              <div className="guidanceIntro">
                Keep it simple and consistent. These are generic coaching cues
                until live analysis is integrated.
              </div>

              <div className="guidanceGrid">
                <div>
                  <div className="listTitle">Do’s</div>
                  <ul className="ul">
                    <li className="li">
                      Stand side-on and keep your non-racket arm up.
                    </li>
                    <li className="li">Prepare early: elbow up, shoulder relaxed.</li>
                    <li className="li">
                      Accelerate through contact with a full follow-through.
                    </li>
                  </ul>
                </div>

                <div>
                  <div className="listTitle">Don’ts</div>
                  <ul className="ul">
                    <li className="li">Don’t hit with a locked elbow or stiff wrist.</li>
                    <li className="li">Don’t drop your shoulder before contact.</li>
                    <li className="li">Don’t stop the swing immediately after impact.</li>
                  </ul>
                </div>
              </div>
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
