"use server";

import { revalidatePath } from "next/cache";

import { currentSession } from "@/lib/auth";
import { decide, getProposal, WORKSPACE } from "@/lib/caliper";

export type DecisionResult = { ok: true; status: string } | { ok: false; message: string; hint?: string | null };

/* Approve or reject a proposal as the signed-in person, with their own token.
 *
 * Server actions are reachable without the page, so this checks for itself: the
 * session must still be a person's token with a role in this workspace, and the
 * proposal must be in this workspace (anything else is "not found"). Then the API
 * checks again: the approver's role, that it isn't their own proposal, and the caps,
 * so a stale page can't approve something that no longer fits. */
export async function decideProposal(id: string, verb: "approve" | "reject", note: string): Promise<DecisionResult> {
  if (verb !== "approve" && verb !== "reject") return { ok: false, message: "Unknown decision." };
  const session = await currentSession();
  if (!session.ok) {
    return {
      ok: false,
      message:
        session.reason === "unreachable"
          ? "Can't reach the Caliper API, so the decision wasn't recorded."
          : "You're signed out, so the decision wasn't recorded.",
      hint: session.reason === "unreachable" ? session.message : "Sign in again with your personal token, then decide.",
    };
  }
  const found = await getProposal(id);
  if (!found.ok || found.data.workspace_id !== WORKSPACE) {
    if (!found.ok && found.unreachable) return { ok: false, message: "Can't reach the Caliper API." };
    return { ok: false, message: `No proposal ${id} in this workspace.` };
  }
  const res = await decide(id, verb, note.trim().slice(0, 2000), session.token);
  if (!res.ok) {
    const first = res.errors[0];
    return { ok: false, message: first?.message ?? "The API refused the decision.", hint: first?.hint };
  }
  revalidatePath("/", "layout");
  return { ok: true, status: res.data.status };
}
