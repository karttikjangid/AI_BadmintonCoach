import React from "react";

export default function Field({ label, error, children }) {
  return (
    <div className="auth-field">
      <label className="auth-label">{label}</label>
      {children}
      {error ? <div className="auth-error">{error}</div> : null}
    </div>
  );
}
