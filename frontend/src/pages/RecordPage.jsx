import React, { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import Navbar from "../components/Navbar.jsx";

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
    <div style={styles.shell}>
      <Navbar />

      <main style={styles.main}>
        <header style={styles.pageHeader}>
          <div>
            <h1 style={styles.h1}>Recording</h1>
            <p style={styles.subtext}>
              Connect a camera source and follow the live guidance. (No real camera
              connection yet.)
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
            </div>

            <div style={styles.qrRow}>
              <div style={styles.qrBox} aria-hidden="true">
                <div style={styles.qrInner}>QR Code</div>
              </div>

              <div style={styles.qrTextCol}>
                <div style={styles.label}>Scan to connect external device camera</div>
                <div style={styles.muted}>
                  Use your phone camera for a better angle, or fall back to this
                  device.
                </div>

                <div style={styles.buttonRow}>
                  <button type="button" style={styles.primary} onClick={startCamera}>
                    {cameraActive ? "Camera Active" : "Use This Device Camera"}
                  </button>

                  {cameraActive ? (
                    <button type="button" style={styles.secondary} onClick={stopCamera}>
                      Stop
                    </button>
                  ) : null}
                </div>

                {cameraError ? (
                  <div style={styles.inlineError} role="status" aria-live="polite">
                    {cameraError}
                  </div>
                ) : null}
              </div>
            </div>

            <div style={styles.previewTitle}>Camera Preview</div>
            <div style={styles.previewBox}>
              <video
                ref={videoRef}
                style={styles.video}
                playsInline
                muted
                autoPlay
              />

              {!cameraActive ? (
                <div style={styles.previewOverlay} aria-hidden="true">
                  <div style={styles.previewText}>Camera Preview</div>
                </div>
              ) : null}
            </div>
          </section>

          {/* RIGHT: Guidance */}
          <section style={styles.panel} aria-label="Live AI Coach Guidance">
            <div style={styles.panelHeader}>
              <h2 style={styles.h2}>Live AI Coach Guidance</h2>
            </div>

            <div style={styles.guidanceCard}>
              <div style={styles.guidanceIntro}>
                Keep it simple and consistent. These are generic coaching cues
                until live analysis is integrated.
              </div>

              <div style={styles.guidanceGrid}>
                <div>
                  <div style={styles.listTitle}>Do’s</div>
                  <ul style={styles.ul}>
                    <li style={styles.li}>
                      Stand side-on and keep your non-racket arm up.
                    </li>
                    <li style={styles.li}>Prepare early: elbow up, shoulder relaxed.</li>
                    <li style={styles.li}>
                      Accelerate through contact with a full follow-through.
                    </li>
                  </ul>
                </div>

                <div>
                  <div style={styles.listTitle}>Don’ts</div>
                  <ul style={styles.ul}>
                    <li style={styles.li}>Don’t hit with a locked elbow or stiff wrist.</li>
                    <li style={styles.li}>Don’t drop your shoulder before contact.</li>
                    <li style={styles.li}>Don’t stop the swing immediately after impact.</li>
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
