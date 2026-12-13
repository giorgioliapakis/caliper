/* The signed-in person's session (server only).
 *
 * A person signs in with their own personal `crf_` token (issued with
 * `caliper auth token --for user:<email> -w <workspace>`). The app checks it with
 * GET /api/whoami and keeps it in an httpOnly, SameSite=strict cookie (secure
 * when served over https), so the browser never sees it and other sites can't
 * send it. Every API call from a page or a server action uses that person's
 * token; the app holds no token of its own (D100). OIDC replaces this in M6. */

import { cookies, headers } from "next/headers";

import { SESSION_COOKIE } from "@/lib/session-cookie";

export { SESSION_COOKIE };
/** Sign in again after this long, even if the token still works. */
const MAX_AGE_SECONDS = 12 * 60 * 60;

export async function sessionToken(): Promise<string | null> {
  return (await cookies()).get(SESSION_COOKIE)?.value || null;
}

/** True when the request reached us over https (directly or through a proxy). */
async function overHttps(): Promise<boolean> {
  const h = await headers();
  const forwarded = h.get("x-forwarded-proto");
  if (forwarded) return forwarded.split(",")[0]!.trim() === "https";
  return (h.get("origin") ?? h.get("referer") ?? "").startsWith("https://");
}

export async function startSession(token: string) {
  (await cookies()).set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "strict",
    secure: await overHttps(),
    path: "/",
    maxAge: MAX_AGE_SECONDS,
  });
}

export async function endSession() {
  (await cookies()).delete(SESSION_COOKIE);
}
