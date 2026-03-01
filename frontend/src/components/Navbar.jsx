import React from "react";
import { useNavigate } from "react-router-dom";

export default function Navbar({ title = "Badminton Coach" }) {
  const navigate = useNavigate();

  return (
    <header style={styles.header}>
      <div style={styles.inner}>
        <div style={styles.brand}>
          <div style={styles.logo} aria-hidden="true">
            BC
          </div>
          <span style={styles.title}>{title}</span>
        </div>

        <button type="button" style={styles.logout} onClick={() => navigate("/")}
          aria-label="Logout">
          Logout
        </button>
      </div>
    </header>
  );
}

const styles = {
  header: {
    position: "sticky",
    top: 0,
    zIndex: 10,
    backdropFilter: "blur(10px)",
    background: "rgba(11, 16, 32, 0.72)",
    borderBottom: "1px solid rgba(255,255,255,0.08)",
  },
  inner: {
    maxWidth: 1100,
    margin: "0 auto",
    padding: "14px 18px",
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 16,
  },
  brand: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    minWidth: 0,
  },
  logo: {
    width: 36,
    height: 36,
    borderRadius: 12,
    display: "grid",
    placeItems: "center",
    fontWeight: 800,
    letterSpacing: 0.6,
    color: "rgba(255, 255, 255, 0.95)",
    background:
      "linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(34, 211, 238, 0.75))",
    boxShadow: "0 10px 24px rgba(124, 58, 237, 0.18)",
    flex: "0 0 auto",
  },
  title: {
    fontSize: 14,
    fontWeight: 650,
    color: "rgba(255,255,255,0.92)",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  logout: {
    cursor: "pointer",
    borderRadius: 12,
    padding: "10px 12px",
    border: "1px solid rgba(255,255,255,0.14)",
    background: "rgba(255,255,255,0.06)",
    color: "rgba(255,255,255,0.88)",
    fontWeight: 600,
  },
};
