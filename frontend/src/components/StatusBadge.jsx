import React from "react";

export default function StatusBadge({ state, eventCount = 0 }) {
  if (state === "live") {
    return <span className="badge-live">● LIVE</span>;
  }
  if (state === "connecting") {
    return <span className="badge-connecting">● Connecting…</span>;
  }
  if (state === "events") {
    const label = eventCount > 0
      ? `● ${eventCount} event${eventCount !== 1 ? "s" : ""}`
      : "● Waiting\u2026";
    return (
      <span className={eventCount > 0 ? "badge-live" : "badge-connecting"}>
        {label}
      </span>
    );
  }
  return <span className="badge-idle">○ Offline</span>;
}
