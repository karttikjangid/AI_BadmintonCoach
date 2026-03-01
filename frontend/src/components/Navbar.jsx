import React from "react";
import { useNavigate } from "react-router-dom";

import logo from "../assets/batmento-logo.png";
import "./Navbar.css";

export default function Navbar({ title = "BatMento" }) {
  const navigate = useNavigate();

  return (
    <header className="navbar">
      <div className="navbar__inner">
        <div className="navbar__brand">
          <button
            type="button"
            className="navbar__logoButton"
            onClick={() => navigate("/home")}
            aria-label="Go to home"
          >
            <img className="navbar__logoImg" src={logo} alt="BatMento" />
          </button>
          <span className="navbar__title">{title}</span>
        </div>

        <button
          type="button"
          className="navbar__logout"
          onClick={() => navigate("/")}
          aria-label="Logout"
        >
          Logout
        </button>
      </div>
    </header>
  );
}
