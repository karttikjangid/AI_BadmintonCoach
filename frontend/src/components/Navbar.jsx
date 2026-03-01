import React from "react";
import { useNavigate } from "react-router-dom";

import "../styles/navbar.css";

export default function Navbar({ title = "Badminton Coach" }) {
  const navigate = useNavigate();

  return (
    <header className="navbar-header">
      <div className="navbar-inner">
        <div className="navbar-brand">
          <div className="navbar-logo" aria-hidden="true">
            BC
          </div>
          <span className="navbar-title">{title}</span>
        </div>

        <button
          type="button"
          className="navbar-logout"
          onClick={() => navigate("/")}
          aria-label="Logout"
        >
          Logout
        </button>
      </div>
    </header>
  );
}
