import React, { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import Field from "../components/Field.jsx";
import {
  EXPERIENCE_LEVELS,
  GUIDANCE_LEVELS,
  initialValues,
  validate,
} from "../utils/validation.js";

import "../styles/auth.css";

export default function AuthPage() {
  const navigate = useNavigate();
  const [mode, setMode] = useState("login");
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
    const nextTouched = {
      name: true, age: true, email: true,
      password: true, experienceLevel: true, guidanceLevel: true,
    };
    setTouched(nextTouched);

    const currentErrors = validate(values, mode);
    if (Object.keys(currentErrors).length > 0) {
      setSubmitStatus({ type: "error", message: "Please fix the errors above." });
      return;
    }

    const action = mode === "login" ? "Logged in" : "Registered";
    setSubmitStatus({ type: "success", message: `${action} successfully.` });
    navigate("/home");
  }

  const isLogin = mode === "login";

  return (
    <div className="auth-shell">
      <div className="auth-card" role="region" aria-label="Authentication">
        <header className="auth-header">
          <div className="auth-brand">
            <div className="auth-logo" aria-hidden="true">BC</div>
            <div>
              <h1 className="auth-title">Badminton Coach</h1>
              <p className="auth-subtitle">
                {isLogin ? "Sign in to continue" : "Create your account"}
              </p>
            </div>
          </div>

          <div className="auth-mode-toggle" role="tablist" aria-label="Auth mode">
            <button
              type="button"
              className={`auth-toggle${isLogin ? " active" : ""}`}
              onClick={() => resetForm("login")}
              role="tab"
              aria-selected={isLogin}
            >
              Login
            </button>
            <button
              type="button"
              className={`auth-toggle${!isLogin ? " active" : ""}`}
              onClick={() => resetForm("register")}
              role="tab"
              aria-selected={!isLogin}
            >
              Register
            </button>
          </div>
        </header>

        <form className="auth-form" onSubmit={onSubmit} noValidate>
          {!isLogin ? (
            <div className="auth-grid">
              <Field label="Name" error={touched.name ? errors.name : null}>
                <input
                  className={`auth-input${touched.name && errors.name ? " auth-invalid" : ""}`}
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
                  className={`auth-input${touched.age && errors.age ? " auth-invalid" : ""}`}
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
              className={`auth-input${touched.email && errors.email ? " auth-invalid" : ""}`}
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
              className={`auth-input${touched.password && errors.password ? " auth-invalid" : ""}`}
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
            <div className="auth-grid">
              <Field
                label="Experience level"
                error={touched.experienceLevel ? errors.experienceLevel : null}
              >
                <select
                  className={`auth-select${touched.experienceLevel && errors.experienceLevel ? " auth-invalid" : ""}`}
                  name="experienceLevel"
                  value={values.experienceLevel}
                  onChange={(e) => setField("experienceLevel", e.target.value)}
                  onBlur={() => markTouched("experienceLevel")}
                >
                  {EXPERIENCE_LEVELS.map((v) => (
                    <option key={v} value={v}>{v}</option>
                  ))}
                </select>
              </Field>

              <Field
                label="Guidance level required"
                error={touched.guidanceLevel ? errors.guidanceLevel : null}
              >
                <select
                  className={`auth-select${touched.guidanceLevel && errors.guidanceLevel ? " auth-invalid" : ""}`}
                  name="guidanceLevel"
                  value={values.guidanceLevel}
                  onChange={(e) => setField("guidanceLevel", e.target.value)}
                  onBlur={() => markTouched("guidanceLevel")}
                >
                  {GUIDANCE_LEVELS.map((v) => (
                    <option key={v} value={v}>{v}</option>
                  ))}
                </select>
              </Field>
            </div>
          ) : null}

          {submitStatus ? (
            <div
              className={`auth-status ${submitStatus.type}`}
              role="status"
              aria-live="polite"
            >
              {submitStatus.message}
            </div>
          ) : null}

          <button className="auth-submit" type="submit">
            {isLogin ? "Login" : "Create account"}
          </button>

          <div className="auth-footer">
            <span>{isLogin ? "New here?" : "Already have an account?"}</span>
            <button
              type="button"
              className="auth-link"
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
