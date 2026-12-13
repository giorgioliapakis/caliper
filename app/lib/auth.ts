/* Who is signed in, checked against the API (server only).
 *
 * The app shell, every server action and sign-in itself go through `checkToken`:
 * a valid token, a person's (agents can't sign in; they use the API or MCP),
 * with access to this app's workspace. */

import type { Actor, ApiResult, WhoAmI } from "@/lib/caliper";
import { getWhoAmI, WORKSPACE } from "@/lib/caliper";
import { sessionToken } from "@/lib/session";

export type SessionCheck =
  | { ok: true; token: string; actor: Actor; role: string }
  | {
      ok: false;
      /** signed-out: no cookie; invalid: unknown or revoked token; agent: not a person's token;
       * no-access: no role in this workspace; unreachable: the API didn't answer */
      reason: "signed-out" | "invalid" | "agent" | "no-access" | "unreachable";
      message: string;
    };

export const SIGN_IN_MESSAGES: Record<Exclude<SessionCheck, { ok: true }>["reason"], string> = {
  "signed-out": "Sign in with your personal Caliper token.",
  invalid: "That token isn't valid. It may have been revoked; ask an admin for a new one.",
  agent:
    "That's an agent's token. Agents can't sign in to the app: they read and propose through the API or MCP. Sign in with your own token.",
  "no-access": `That token has no role in this workspace (${WORKSPACE}). Ask an admin to grant you one and issue a token for it.`,
  unreachable: "Can't reach the Caliper API to check the token. Start it with `uv run caliper serve --port 8700`.",
};

function judge(token: string, me: ApiResult<WhoAmI>): SessionCheck {
  if (!me.ok) {
    const reason = me.unreachable ? "unreachable" : "invalid";
    return { ok: false, reason, message: SIGN_IN_MESSAGES[reason] };
  }
  if (me.data.actor.kind !== "user") return { ok: false, reason: "agent", message: SIGN_IN_MESSAGES.agent };
  const role = me.data.workspaces.find((w) => w.workspace_id === WORKSPACE)?.role;
  if (!role) return { ok: false, reason: "no-access", message: SIGN_IN_MESSAGES["no-access"] };
  return { ok: true, token, actor: me.data.actor, role };
}

/** Check a token someone is signing in with. */
export async function checkToken(token: string): Promise<SessionCheck> {
  return judge(token, await getWhoAmI(token));
}

/** Check the current session's token. Call it in every server action, not just the layout. */
export async function currentSession(): Promise<SessionCheck> {
  const token = await sessionToken();
  if (!token) return { ok: false, reason: "signed-out", message: SIGN_IN_MESSAGES["signed-out"] };
  return judge(token, await getWhoAmI(token));
}
