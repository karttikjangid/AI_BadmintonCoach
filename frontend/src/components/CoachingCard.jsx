import React from "react";

export default function CoachingCard({ event, fresh }) {
  const pct = Math.round((event.confidence ?? 0) * 100);
  const flags = event.flags ?? [];
  const followOk = event.follow_through_ok !== false;
  const time = new Date(event.ts).toLocaleTimeString();
  const isSmash = event.shot_type === "SMASH";

  return (
    <div className={`coaching-card${fresh ? " fresh" : ""}`}>
      <div className="coaching-card-header">
        <span className={isSmash ? "coaching-shot-smash" : "coaching-shot-controlled"}>
          {event.shot_type ?? "UNKNOWN"}
        </span>
        <span className="coaching-conf">{pct}% confidence</span>
        <span className="coaching-time">{time}</span>
      </div>
      <div className="coaching-meta">
        Follow-through: {followOk ? "\u2713 complete" : "\u2717 short"}
      </div>
      {flags.length > 0 ? (
        <div className="coaching-flag-list">
          {flags.map((f) => (
            <span key={f} className="coaching-flag-tag">{f.replace(/_/g, " ")}</span>
          ))}
        </div>
      ) : (
        <div className="coaching-clean">Clean execution — no issues.</div>
      )}
    </div>
  );
}
