/** The session cookie's name; its own module so the proxy doesn't import next/headers. */
export const SESSION_COOKIE = "caliper_session";
/** Set by the proxy on signed-in requests: the path being rendered. */
export const PATH_HEADER = "x-caliper-path";
