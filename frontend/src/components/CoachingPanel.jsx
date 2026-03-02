import React from "react";
import CoachingCard from "./CoachingCard.jsx";
import StatusBadge from "./StatusBadge.jsx";

export default function CoachingPanel({ isLive, coachingEvents, participants, coachProcessing }) {
  const coachConnected = participants.some((id) => id === "badminton-coach");

  let waitingMessage;
  if (coachProcessing) {
    waitingMessage = "AI coach is analyzing your video. Perform a stroke to get feedback\u2026";
  } else if (coachConnected) {
    waitingMessage = "AI coach connected. Waiting for video processing to start\u2026";
  } else {
    waitingMessage = "Waiting for AI coach to join the call\u2026 Make sure the backend agent is running.";
  }

  return (
    <section className="record-panel" aria-label="Live AI Coach Guidance">
      <div className="record-panel-header">
        <h2 className="record-h2">Live AI Coach Guidance</h2>
        {isLive && (
          <StatusBadge state="events" eventCount={coachingEvents.length} />
        )}
      </div>

      {isLive ? (
        <div className="record-coaching-feed">
          {coachingEvents.length === 0 ? (
            <div className="record-coaching-waiting">
              {waitingMessage}
            </div>
          ) : (
            coachingEvents.map((evt, i) => (
              <CoachingCard key={evt.ts} event={evt} fresh={i === 0} />
            ))
          )}
        </div>
      ) : (
        <div className="record-guidance-card">
          <div className="record-guidance-intro">
            Keep it simple and consistent. These are generic coaching cues
            until live analysis is integrated.
          </div>
          <div className="record-guidance-grid">
            <div>
              <div className="record-list-title">Do's</div>
              <ul className="record-ul">
                <li className="record-li">Stand side-on and keep your non-racket arm up.</li>
                <li className="record-li">Prepare early: elbow up, shoulder relaxed.</li>
                <li className="record-li">Accelerate through contact with a full follow-through.</li>
              </ul>
            </div>
            <div>
              <div className="record-list-title">Don'ts</div>
              <ul className="record-ul">
                <li className="record-li">Don't hit with a locked elbow or stiff wrist.</li>
                <li className="record-li">Don't drop your shoulder before contact.</li>
                <li className="record-li">Don't stop the swing immediately after impact.</li>
              </ul>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
