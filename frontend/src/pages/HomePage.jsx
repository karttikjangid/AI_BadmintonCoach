import React from "react";
import { useNavigate } from "react-router-dom";

import Navbar from "../components/Navbar.jsx";
import "./HomePage.css";

import "../styles/home.css";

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
    <div className="home-shell">
      <Navbar />

      <main className="home-main">
        <section className="home-record-section" aria-label="Record">
          <h1 className="home-h1">Record</h1>
          <p className="home-subtext">
            Start a new session to capture a stroke and get coaching feedback.
          </p>

          <button
            type="button"
            className="home-start-btn"
            onClick={() => navigate("/record")}
          >
            Start Recording
          </button>
        </section>

        <section className="home-history-section" aria-label="Previous Actions Recorded">
          <div className="home-section-header">
            <h2 className="home-h2">Previous Actions Recorded</h2>
            <span className="home-pill">{dummyActions.length} items</span>
          </div>

          <div className="home-scroll">
            {dummyActions.slice(0, 5).map((msg, idx) => (
              <div key={idx} className="home-history-card">
                <div className="home-history-title">Action #{idx + 1}</div>
                <div className="home-history-text">{msg}</div>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
