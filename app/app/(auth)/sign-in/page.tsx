import type { Metadata } from "next";

import { SignInForm } from "@/components/caliper/sign-in-form";
import { SIGN_IN_MESSAGES, type SessionCheck } from "@/lib/auth";

export const metadata: Metadata = { title: "Sign in" };

type Reason = Exclude<SessionCheck, { ok: true }>["reason"];

/* Where the app sends anyone without a working session. `reason` says why they're here
 * (an expired or revoked token, say); `next` is where to go after signing in. */
export default async function SignInPage({ searchParams }: PageProps<"/sign-in">) {
  const params = await searchParams;
  const next = typeof params.next === "string" ? params.next : "/";
  const reason = typeof params.reason === "string" && params.reason in SIGN_IN_MESSAGES ? (params.reason as Reason) : null;
  return <SignInForm next={next} notice={reason && reason !== "signed-out" ? SIGN_IN_MESSAGES[reason] : null} />;
}
