/**
 * Auth API client - calls /api/auth/* endpoints
 *
 * All requests use credentials: 'include' so the express-session cookie is
 * sent on cross-origin deployments (when VITE_API_BASE_URL points elsewhere).
 * The server's CORS config explicitly allows credentialed requests from
 * FRONTEND_URL.
 */

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

/**
 * Public user shape returned by the server. Mirrors `PublicUser` in
 * `frontend/server/models/user.ts`. Sensitive fields (passwordHash,
 * verificationToken, resetToken) are stripped server-side and never reach
 * the client.
 */
export interface User {
  id: string;
  email: string;
  createdAt: string;
  emailVerified: boolean;
}

/**
 * Error thrown by auth helpers. Includes the HTTP status so callers can
 * distinguish "not logged in" (401) from validation errors (400) and from
 * server errors (5xx) without re-parsing the response.
 */
export class AuthError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "AuthError";
    this.status = status;
  }
}

/**
 * Parse a server error response. The auth routes return JSON like
 * `{ error: "..." }` for ordinary failures and `{ error: "Validation
 * failed", details: [...] }` for express-validator rejections. Pick the
 * most specific message we can find.
 */
async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body?.details?.[0]?.message) return body.details[0].message;
    if (typeof body?.error === "string") return body.error;
  } catch {
    // Non-JSON response (e.g. 500 from a crash). Fall through.
  }
  return `Request failed (${res.status})`;
}

async function authFetch(path: string, init?: RequestInit): Promise<Response> {
  return fetch(`${API_BASE}${path}`, {
    ...init,
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
}

/** Who is using the site right now. Being signed out is the normal case. */
export interface SessionInfo {
  /** The signed-in account, or null. */
  user: User | null;
  /** True once this browser has uploaded something without an account. */
  guest: boolean;
}

/**
 * Fetch the current session. Signed-out visitors get `{ user: null }` with a
 * 200, so any thrown error here is a real failure (5xx, network).
 */
export async function getSession(): Promise<SessionInfo> {
  const res = await authFetch("/api/auth/session", { method: "GET" });
  if (!res.ok) {
    throw new AuthError(await parseError(res), res.status);
  }
  const body = await res.json();
  return { user: (body?.user as User) ?? null, guest: body?.guest === true };
}

/** Result of signing in or up. */
export interface AuthResult {
  user: User;
  /** Analyses this browser ran as a guest that were moved into the account. */
  claimedJobs: number;
}

async function authResult(res: Response): Promise<AuthResult> {
  if (!res.ok) {
    throw new AuthError(await parseError(res), res.status);
  }
  const body = await res.json();
  return {
    user: body.user as User,
    claimedJobs: typeof body?.claimedJobs === "number" ? body.claimedJobs : 0,
  };
}

/**
 * Sign up a new account. The server logs the user in via the same response,
 * so the returned user is already authenticated for follow-up requests.
 */
export async function signup(email: string, password: string): Promise<AuthResult> {
  return authResult(
    await authFetch("/api/auth/signup", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    })
  );
}

/**
 * Log in with email + password. Server creates a session and the cookie
 * is set on the response, so subsequent calls are authenticated.
 */
export async function login(email: string, password: string): Promise<AuthResult> {
  return authResult(
    await authFetch("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    })
  );
}

/**
 * End the current session.
 */
export async function logout(): Promise<void> {
  const res = await authFetch("/api/auth/logout", { method: "POST" });
  if (!res.ok) {
    throw new AuthError(await parseError(res), res.status);
  }
}
