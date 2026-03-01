import React, { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import logo from "../assets/batmento-logo.png";
import "./AuthPage.css";

const EXPERIENCE_LEVELS = ["Beginner", "Intermediate", "Advanced"];
const GUIDANCE_LEVELS = [
  "Basic",
  "Performance Improvement",
  "Professional Training",
];

const initialValues = {
  name: "",
  age: "",
  email: "",
  password: "",
  experienceLevel: "Beginner",
  guidanceLevel: "Basic",
};

function isValidEmail(email) {
  // Reasonably strict without being overkill
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim());
}

function validate(values, mode) {
  const errors = {};
  const isLogin = mode === "login";

  // --- Login mode: only email + password ---
  if (isLogin) {
    if (!values.email.trim()) errors.email = "Email is required.";
    if (values.email.trim() && !isValidEmail(values.email)) {
      errors.email = "Enter a valid email address.";
    }

    if (!values.password) errors.password = "Password is required.";
    if (values.password && values.password.length < 6) {
      errors.password = "Password must be at least 6 characters.";
    }

    return errors;
  }

  // --- Register mode: validate all fields ---

  // Required fields
  if (!values.name.trim()) errors.name = "Name is required.";
  if (!String(values.age).trim()) errors.age = "Age is required.";
  if (!values.email.trim()) errors.email = "Email is required.";
  if (!values.password) errors.password = "Password is required.";

  // Age sanity (basic)
  if (String(values.age).trim()) {
    const ageNum = Number(values.age);
    if (Number.isNaN(ageNum)) errors.age = "Age must be a number.";
    else if (ageNum <= 0) errors.age = "Age must be greater than 0.";
    else if (ageNum > 120) errors.age = "Age seems invalid.";
  }

  // Email format
  if (values.email.trim() && !isValidEmail(values.email)) {
    errors.email = "Enter a valid email address.";
  }

  // Password length
  if (values.password && values.password.length < 6) {
    errors.password = "Password must be at least 6 characters.";
  }

  // Dropdowns as required (defensive)
  if (!values.experienceLevel) {
    errors.experienceLevel = "Experience level is required.";
  }
  if (!values.guidanceLevel) {
    errors.guidanceLevel = "Guidance level is required.";
  }

  return errors;
}

function Field({ label, error, children }) {
  return (
    <div className="field">
      <label className="label">{label}</label>
      {children}
      {error ? <div className="error">{error}</div> : null}
    </div>
  );
}

export default function AuthPage() {
  const navigate = useNavigate();
  const [mode, setMode] = useState("login"); // 'login' | 'register'
  const [values, setValues] = useState(initialValues);
  const [touched, setTouched] = useState({});
  const [submitStatus, setSubmitStatus] = useState(null);

  const errors = useMemo(() => validate(values, mode), [values, mode]);

  function setField(name, value) {
    setValues((prev) => ({ ...prev, [name]: value }));
  }

  function markTouched(name) {
    setTouched((prev) => ({ ...prev, [name]: true }));
  }

  function resetForm(nextMode = mode) {
    setValues(initialValues);
    setTouched({});
    setSubmitStatus(null);
    setMode(nextMode);
  }

  function onSubmit(e) {
    e.preventDefault();

    // mark all possibly visible fields as touched to surface errors
    const nextTouched = {
      name: true,
      age: true,
      email: true,
      password: true,
      experienceLevel: true,
      guidanceLevel: true,
    };
    setTouched(nextTouched);

    const currentErrors = validate(values, mode);
    const hasErrors = Object.keys(currentErrors).length > 0;
    if (hasErrors) {
      setSubmitStatus({ type: "error", message: "Please fix the errors above." });
      return;
    }

    // Placeholder action: integrate with real auth later.
    const action = mode === "login" ? "Logged in" : "Registered";
    setSubmitStatus({
      type: "success",
      message: `${action} successfully.`,
    });

    navigate("/home");
  }

  const isLogin = mode === "login";

  return (
    <div className="auth-shell">
      <div className="card" role="region" aria-label="Authentication">
        <header className="header">
          <div className="brand">
            <button
              type="button"
              className="brandLogoButton"
              aria-label="Go to home"
            >
              <img className="logoImg" src={logo} alt="BatMento" />
            </button>
            <div>
              <h1 className="title">BatMento</h1>
              <p className="subtitle">
                {isLogin ? "Sign in to continue" : "Create your account"}
              </p>
            </div>
          </div>

          <div className="mode-toggle" role="tablist" aria-label="Auth mode">
            <button
              type="button"
              className={`toggle ${isLogin ? "active" : ""}`}
              onClick={() => resetForm("login")}
              role="tab"
              aria-selected={isLogin}
            >
              Login
            </button>
            <button
              type="button"
              className={`toggle ${!isLogin ? "active" : ""}`}
              onClick={() => resetForm("register")}
              role="tab"
              aria-selected={!isLogin}
            >
              Register
            </button>
          </div>
        </header>

        <form className="form" onSubmit={onSubmit} noValidate>
          {!isLogin ? (
            <div className="grid">
              <Field label="Name" error={touched.name ? errors.name : null}>
                <input
                  className={`input ${touched.name && errors.name ? "invalid" : ""}`}
                  type="text"
                  name="name"
                  value={values.name}
                  onChange={(e) => setField("name", e.target.value)}
                  onBlur={() => markTouched("name")}
                  placeholder="Your full name"
                  autoComplete="name"
                />
              </Field>

              <Field label="Age" error={touched.age ? errors.age : null}>
                <input
                  className={`input ${touched.age && errors.age ? "invalid" : ""}`}
                  type="number"
                  name="age"
                  value={values.age}
                  onChange={(e) => setField("age", e.target.value)}
                  onBlur={() => markTouched("age")}
                  placeholder="e.g. 22"
                  min={1}
                  max={120}
                  inputMode="numeric"
                />
              </Field>
            </div>
          ) : null}

          <Field label="Email" error={touched.email ? errors.email : null}>
            <input
              className={`input ${touched.email && errors.email ? "invalid" : ""}`}
              type="email"
              name="email"
              value={values.email}
              onChange={(e) => setField("email", e.target.value)}
              onBlur={() => markTouched("email")}
              placeholder="you@domain.com"
              autoComplete="email"
            />
          </Field>

          <Field label="Password" error={touched.password ? errors.password : null}>
            <input
              className={`input ${touched.password && errors.password ? "invalid" : ""}`}
              type="password"
              name="password"
              value={values.password}
              onChange={(e) => setField("password", e.target.value)}
              onBlur={() => markTouched("password")}
              placeholder="Minimum 6 characters"
              autoComplete={isLogin ? "current-password" : "new-password"}
            />
          </Field>

          {!isLogin ? (
            <div className="grid">
              <Field
                label="Experience level"
                error={touched.experienceLevel ? errors.experienceLevel : null}
              >
                <select
                  className={`select ${
                    touched.experienceLevel && errors.experienceLevel ? "invalid" : ""
                  }`}
                  name="experienceLevel"
                  value={values.experienceLevel}
                  onChange={(e) => setField("experienceLevel", e.target.value)}
                  onBlur={() => markTouched("experienceLevel")}
                >
                  {EXPERIENCE_LEVELS.map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </Field>

              <Field
                label="Guidance level required"
                error={touched.guidanceLevel ? errors.guidanceLevel : null}
              >
                <select
                  className={`select ${
                    touched.guidanceLevel && errors.guidanceLevel ? "invalid" : ""
                  }`}
                  name="guidanceLevel"
                  value={values.guidanceLevel}
                  onChange={(e) => setField("guidanceLevel", e.target.value)}
                  onBlur={() => markTouched("guidanceLevel")}
                >
                  {GUIDANCE_LEVELS.map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
          ) : null}

          {submitStatus ? (
            <div
              className={`status ${submitStatus.type}`}
              role="status"
              aria-live="polite"
            >
              {submitStatus.message}
            </div>
          ) : null}

          <button className="submit" type="submit">
            {isLogin ? "Login" : "Create account"}
          </button>

          <div className="footer">
            <span className="hint">{isLogin ? "New here?" : "Already have an account?"}</span>
            <button
              type="button"
              className="link"
              onClick={() => resetForm(isLogin ? "register" : "login")}
            >
              {isLogin ? "Register" : "Login"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
