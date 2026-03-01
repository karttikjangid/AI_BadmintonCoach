import React, { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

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
      <style>{css}</style>

      <div className="card" role="region" aria-label="Authentication">
        <header className="header">
          <div className="brand">
            <div className="logo" aria-hidden="true">
              BC
            </div>
            <div>
              <h1 className="title">Badminton Coach</h1>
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

const css = `
  :root {
    --bg0: #070A12;
    --bg1: #0B1020;
    --card: rgba(255, 255, 255, 0.06);
    --cardBorder: rgba(255, 255, 255, 0.10);
    --text: rgba(255, 255, 255, 0.92);
    --muted: rgba(255, 255, 255, 0.70);
    --muted2: rgba(255, 255, 255, 0.55);
    --primary: #7C3AED; /* violet */
    --primary2: #22D3EE; /* cyan */
    --danger: #FB7185;
    --ok: #34D399;
    --shadow: 0 20px 60px rgba(0, 0, 0, 0.45);
    --radius: 18px;
  }

  * { box-sizing: border-box; }

  .auth-shell {
    min-height: 100vh;
    display: grid;
    place-items: center;
    padding: 24px;
    background:
      radial-gradient(1200px 600px at 10% 10%, rgba(124, 58, 237, 0.35), transparent 55%),
      radial-gradient(900px 500px at 95% 5%, rgba(34, 211, 238, 0.22), transparent 55%),
      radial-gradient(800px 500px at 30% 90%, rgba(34, 211, 238, 0.14), transparent 55%),
      linear-gradient(180deg, var(--bg0), var(--bg1));
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
  }

  .card {
    width: min(920px, 100%);
    background: var(--card);
    border: 1px solid var(--cardBorder);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    backdrop-filter: blur(14px);
    overflow: hidden;
  }

  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 22px 22px 16px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
    min-width: 0;
  }

  .logo {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    display: grid;
    place-items: center;
    font-weight: 700;
    letter-spacing: 0.6px;
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(34, 211, 238, 0.75));
    color: rgba(255, 255, 255, 0.95);
    box-shadow: 0 8px 30px rgba(124, 58, 237, 0.25);
  }

  .title {
    font-size: 16px;
    margin: 0;
    line-height: 1.2;
  }

  .subtitle {
    margin: 3px 0 0;
    color: var(--muted);
    font-size: 13px;
  }

  .mode-toggle {
    display: inline-flex;
    padding: 4px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 999px;
  }

  .toggle {
    cursor: pointer;
    border: 0;
    background: transparent;
    color: var(--muted);
    font-size: 13px;
    padding: 10px 14px;
    border-radius: 999px;
    transition: background 140ms ease, color 140ms ease;
  }

  .toggle.active {
    background: rgba(255, 255, 255, 0.10);
    color: var(--text);
  }

  .form {
    padding: 20px 22px 22px;
    display: grid;
    gap: 14px;
  }

  .grid {
    display: grid;
    gap: 14px;
    grid-template-columns: 1fr;
  }

  @media (min-width: 740px) {
    .form { padding: 22px 26px 26px; }
    .grid { grid-template-columns: 1fr 1fr; }
    .header { padding: 24px 26px 16px; }
  }

  .field {
    display: grid;
    gap: 8px;
  }

  .label {
    font-size: 12px;
    color: var(--muted);
  }

  .input, .select {
    width: 100%;
    padding: 12px 12px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.14);
    background: rgba(10, 14, 28, 0.55);
    color: var(--text);
    outline: none;
    transition: border-color 140ms ease, box-shadow 140ms ease;
  }

  .input::placeholder { color: rgba(255,255,255,0.35); }

  .input:focus, .select:focus {
    border-color: rgba(124, 58, 237, 0.7);
    box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.18);
  }

  .invalid {
    border-color: rgba(251, 113, 133, 0.65) !important;
    box-shadow: 0 0 0 4px rgba(251, 113, 133, 0.14) !important;
  }

  .error {
    color: rgba(251, 113, 133, 0.95);
    font-size: 12px;
    line-height: 1.25;
  }

  .status {
    border-radius: 12px;
    padding: 12px;
    border: 1px solid rgba(255,255,255,0.12);
    background: rgba(255, 255, 255, 0.06);
    font-size: 13px;
    color: var(--muted);
  }

  .status.success {
    border-color: rgba(52, 211, 153, 0.35);
    background: rgba(52, 211, 153, 0.08);
    color: rgba(209, 250, 229, 0.92);
  }

  .status.error {
    border-color: rgba(251, 113, 133, 0.35);
    background: rgba(251, 113, 133, 0.08);
    color: rgba(255, 228, 230, 0.92);
  }

  .submit {
    margin-top: 6px;
    border: 0;
    cursor: pointer;
    border-radius: 14px;
    padding: 12px 14px;
    font-weight: 650;
    color: rgba(255, 255, 255, 0.95);
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(34, 211, 238, 0.75));
    box-shadow: 0 14px 35px rgba(124, 58, 237, 0.22);
    transition: transform 120ms ease, filter 120ms ease;
  }

  .submit:active { transform: translateY(1px); }

  .footer {
    display: flex;
    justify-content: center;
    gap: 8px;
    margin-top: 4px;
    color: var(--muted2);
    font-size: 13px;
  }

  .link {
    cursor: pointer;
    border: 0;
    background: transparent;
    color: rgba(34, 211, 238, 0.95);
    padding: 0;
    font-size: 13px;
    text-decoration: underline;
    text-underline-offset: 3px;
  }

  @media (prefers-reduced-motion: reduce) {
    .toggle, .submit, .input, .select { transition: none !important; }
  }
`;
