import { NextResponse, type NextRequest } from "next/server";

import { PATH_HEADER, SESSION_COOKIE } from "@/lib/session-cookie";

/* No session cookie: go to sign-in first, and come back here afterwards. Whether the
 * token in the cookie still works is checked against the API by the app layout and by
 * every server action, not here (D100). */
export function proxy(request: NextRequest) {
  if (request.cookies.get(SESSION_COOKIE)?.value) {
    // Tell the layout where we are, so a stale session can come back here after sign-in.
    const headers = new Headers(request.headers);
    headers.set(PATH_HEADER, request.nextUrl.pathname + request.nextUrl.search);
    return NextResponse.next({ request: { headers } });
  }
  // Server actions check the session themselves and answer "you're signed out" in their
  // own shape; a redirect here would reach them as an unreadable page.
  if (request.headers.has("next-action")) return NextResponse.next();
  const url = request.nextUrl.clone();
  const next = request.nextUrl.pathname + request.nextUrl.search;
  url.pathname = "/sign-in";
  url.search = next === "/" ? "" : `?next=${encodeURIComponent(next)}`;
  return NextResponse.redirect(url);
}

export const config = {
  // Everything but sign-in, Next's own files and static assets.
  matcher: ["/((?!sign-in|_next/static|_next/image|favicon.ico|.*\\.(?:png|jpg|svg|ico|webp|txt)$).*)"],
};
