import React from "react";
import { useNavigate } from "react-router-dom";

import Navbar from "../components/Navbar.jsx";
import "./HomePage.css";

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
    <div className="homeShell">
      <Navbar />

      <main className="homeMain">
        <section className="homeCard recordCard" aria-label="Record">
          <h1 className="homeH1">Record</h1>
          <p className="homeSubtext">
            Start a new session to capture a stroke and get coaching feedback.
          </p>

          <button
            type="button"
            className="primaryBtn"
            onClick={() => navigate("/record")}
          >
            Start Recording
          </button>
        </section>

        <section className="homeCard historyCard" aria-label="Previous Actions Recorded">
          <div className="sectionHeader">
            <h2 className="homeH2">Previous Actions Recorded</h2>
            <span className="pill">{dummyActions.length} items</span>
          </div>

          <div className="scroll">
            {dummyActions.slice(0, 5).map((msg, idx) => (
              <div key={idx} className="actionItem">
                <div className="actionTitle">Action #{idx + 1}</div>
                <div className="actionText">{msg}</div>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
