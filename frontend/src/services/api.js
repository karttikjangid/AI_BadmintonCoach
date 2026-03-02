const TOKEN_SERVER = import.meta.env.VITE_TOKEN_SERVER_URL || "/api";

export async function fetchStreamToken(userId = "player-1") {
  const url = `${TOKEN_SERVER}/token?user_id=${userId}`;
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Token server ${res.status} at ${url}: ${body}`);
  }
  return res.json();
}
