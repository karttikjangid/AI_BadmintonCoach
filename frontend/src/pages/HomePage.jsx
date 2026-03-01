import React from "react";
import { useNavigate } from "react-router-dom";

import Navbar from "../components/Navbar.jsx";

const dummyActions = [
  "Overhead smash — good wrist acceleration.",
  "Controlled clear — focus on follow-through.",
  "Drop shot — improve shoulder preparation.",
  "Drive — keep elbow extension consistent.",
  "Smash attempt — timing slightly early.",
  "Net kill — quick reaction recorded.",
];

export default function HomePage() {
  const navigate = useNavigate();

  return (
    <div style={styles.shell}>
      <Navbar />

      <main style={styles.main}>
        <section style={styles.recordSection} aria-label="Record">
          <h1 style={styles.h1}>Record</h1>
          <p style={styles.subtext}>
            Start a new session to capture a stroke and get coaching feedback.
          </p>

          <button
            type="button"
            style={styles.startButton}
            onClick={() => navigate("/record")}
          >
            Start Recording
          </button>
        </section>

        <section style={styles.historySection} aria-label="Previous Actions Recorded">
          <div style={styles.sectionHeader}>
            <h2 style={styles.h2}>Previous Actions Recorded</h2>
            <span style={styles.pill}>{dummyActions.length} items</span>
          </div>

          <div style={styles.scroll}>
            {dummyActions.slice(0, 5).map((msg, idx) => (
              <div key={idx} style={styles.historyCard}>
                <div style={styles.historyTitle}>Action #{idx + 1}</div>
                <div style={styles.historyText}>{msg}</div>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}

const styles = {
  shell: {
    minHeight: "100vh",
    background:
      "radial-gradient(1100px 520px at 12% 12%, rgba(124,58,237,0.22), transparent 55%), radial-gradient(900px 520px at 92% 10%, rgba(34,211,238,0.16), transparent 55%), linear-gradient(180deg, #070A12, #0B1020)",
    color: "rgba(255,255,255,0.92)",
    fontFamily:
      "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
  },
  main: {
    maxWidth: 1100,
    margin: "0 auto",
    padding: "22px 18px 28px",
    display: "grid",
    gap: 18,
  },
  recordSection: {
    borderRadius: 18,
    padding: 22,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(255,255,255,0.06)",
    boxShadow: "0 20px 60px rgba(0,0,0,0.35)",
    display: "grid",
    gap: 10,
    justifyItems: "start",
  },
  h1: {
    margin: 0,
    fontSize: 18,
    fontWeight: 700,
  },
  subtext: {
    margin: 0,
    color: "rgba(255,255,255,0.72)",
    lineHeight: 1.5,
    maxWidth: 720,
  },
  startButton: {
    marginTop: 10,
    width: "min(420px, 100%)",
    padding: "14px 16px",
    borderRadius: 16,
    border: 0,
    cursor: "pointer",
    fontWeight: 700,
    color: "rgba(255,255,255,0.95)",
    background:
      "linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(34, 211, 238, 0.75))",
    boxShadow: "0 16px 40px rgba(124,58,237,0.22)",
  },
  historySection: {
    borderRadius: 18,
    padding: 22,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(255,255,255,0.06)",
    display: "grid",
    gap: 12,
  },
  sectionHeader: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    flexWrap: "wrap",
  },
  h2: {
    margin: 0,
    fontSize: 14,
    fontWeight: 650,
    color: "rgba(255,255,255,0.90)",
  },
  pill: {
    fontSize: 12,
    padding: "6px 10px",
    borderRadius: 999,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(255,255,255,0.05)",
    color: "rgba(255,255,255,0.70)",
  },
  scroll: {
    maxHeight: 280,
    overflow: "auto",
    display: "grid",
    gap: 10,
    paddingRight: 6,
  },
  historyCard: {
    borderRadius: 14,
    border: "1px solid rgba(255,255,255,0.10)",
    background: "rgba(10, 14, 28, 0.40)",
    padding: 14,
  },
  historyTitle: {
    fontSize: 12,
    fontWeight: 700,
    color: "rgba(255,255,255,0.86)",
  },
  historyText: {
    marginTop: 6,
    fontSize: 13,
    lineHeight: 1.45,
    color: "rgba(255,255,255,0.70)",
  },
};
