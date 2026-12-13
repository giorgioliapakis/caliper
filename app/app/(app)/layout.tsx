import { cookies, headers } from "next/headers";
import { redirect } from "next/navigation";

import { AppShell } from "@/components/app-shell";
import { currentSession } from "@/lib/auth";
import { effectiveStatus, getProposals, getSettings } from "@/lib/caliper";
import { PATH_HEADER } from "@/lib/session-cookie";
import { SITE } from "@/lib/site";

/* Every page here needs a signed-in person (D100). The proxy sends anyone without a
 * session cookie to sign-in; this checks the cookie's token still works, is a person's
 * and has a role in this workspace, and sends them back to sign-in if not. If the API
 * is down the shell still renders and the page explains what's wrong.
 *
 * The sidebar remembers open/collapsed in the `sidebar_state` cookie; reading it here
 * renders the right state on first paint. The shell shows the workspace name, who is
 * signed in and how many proposals wait for a decision. */
export default async function AppLayout({ children }: LayoutProps<"/">) {
  const session = await currentSession();
  if (!session.ok && session.reason !== "unreachable") {
    const here = (await headers()).get(PATH_HEADER) ?? "/";
    const next = here === "/" ? "" : `&next=${encodeURIComponent(here)}`;
    redirect(`/sign-in?reason=${session.reason}${next}`);
  }
  const [cookieStore, settings, pending] = await Promise.all([cookies(), getSettings(), getProposals("pending")]);
  const waiting = pending.ok ? pending.data.filter((p) => effectiveStatus(p) === "pending").length : 0;
  const user = session.ok
    ? {
        name: session.actor.id.split("@")[0]!.replace(/[._-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()),
        email: session.actor.id,
      }
    : { name: "Unknown user", email: "Can't reach the API" };
  return (
    <AppShell
      defaultSidebarOpen={cookieStore.get("sidebar_state")?.value !== "false"}
      context={{
        user,
        workspace: settings.ok ? settings.data.workspace.name : SITE.workspace,
        badges: waiting ? { "/approvals": waiting } : undefined,
      }}
    >
      {children}
    </AppShell>
  );
}
