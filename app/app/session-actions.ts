"use server";

import { redirect } from "next/navigation";

import { checkToken } from "@/lib/auth";
import { endSession, startSession } from "@/lib/session";

export type SignInState = { error: string | null };

/** Only same-app paths, so `?next=` can't send someone to another site. */
function safeNext(raw: FormDataEntryValue | null): string {
  const next = typeof raw === "string" ? raw : "";
  return next.startsWith("/") && !next.startsWith("//") && !next.startsWith("/sign-in") ? next : "/";
}

/* Sign in with a personal token: the API must say it's a person's token with a role in
 * this workspace. Only then does it go in the session cookie. */
export async function signIn(_prev: SignInState, form: FormData): Promise<SignInState> {
  const token = String(form.get("token") ?? "").trim();
  if (!token) return { error: "Paste your personal token." };
  if (!token.startsWith("crf_")) return { error: "Caliper tokens start with crf_. Check you copied all of it." };
  const check = await checkToken(token);
  if (!check.ok) return { error: check.message };
  await startSession(token);
  redirect(safeNext(form.get("next")));
}

export async function signOut() {
  await endSession();
  redirect("/sign-in");
}
