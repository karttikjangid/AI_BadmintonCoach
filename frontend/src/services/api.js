const TOKEN_SERVER = import.meta.env.VITE_TOKEN_SERVER_URL || "/api";

export async function fetchStreamToken(userId = "player-1") {
  const res = await fetch(`${TOKEN_SERVER}/token?user_id=${userId}`);
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Token server responded ${res.status}: ${body}`);
  }
  return res.json();
}
