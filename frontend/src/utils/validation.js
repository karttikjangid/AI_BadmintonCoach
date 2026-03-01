export const EXPERIENCE_LEVELS = ["Beginner", "Intermediate", "Advanced"];
export const GUIDANCE_LEVELS = [
  "Basic",
  "Performance Improvement",
  "Professional Training",
];

export const initialValues = {
  name: "",
  age: "",
  email: "",
  password: "",
  experienceLevel: "Beginner",
  guidanceLevel: "Basic",
};

export function isValidEmail(email) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim());
}

export function validate(values, mode) {
  const errors = {};
  const isLogin = mode === "login";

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

  if (!values.name.trim()) errors.name = "Name is required.";
  if (!String(values.age).trim()) errors.age = "Age is required.";
  if (!values.email.trim()) errors.email = "Email is required.";
  if (!values.password) errors.password = "Password is required.";

  if (String(values.age).trim()) {
    const ageNum = Number(values.age);
    if (Number.isNaN(ageNum)) errors.age = "Age must be a number.";
    else if (ageNum <= 0) errors.age = "Age must be greater than 0.";
    else if (ageNum > 120) errors.age = "Age seems invalid.";
  }

  if (values.email.trim() && !isValidEmail(values.email)) {
    errors.email = "Enter a valid email address.";
  }

  if (values.password && values.password.length < 6) {
    errors.password = "Password must be at least 6 characters.";
  }

  if (!values.experienceLevel) {
    errors.experienceLevel = "Experience level is required.";
  }
  if (!values.guidanceLevel) {
    errors.guidanceLevel = "Guidance level is required.";
  }

  return errors;
}
