"use client";

import * as React from "react";

import { AuthCardFooter, AuthCardHeader, AuthCardShell, AuthLogo, AuthPasswordInput, AuthSubmitButton } from "@/components/blocks/auth-card";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { signIn, type SignInState } from "@/app/session-actions";
import { SITE } from "@/lib/site";

/* Sign in with a personal token. Minimal on purpose: one field, one button. The token is
 * checked on the server and kept in an httpOnly cookie; it never lives in the page. */
export function SignInForm({ next, notice }: { next: string; notice: string | null }) {
  const [state, action, pending] = React.useActionState<SignInState, FormData>(signIn, { error: null });
  const error = state.error ?? notice;
  return (
    <AuthCardShell className="max-w-[400px]">
      <form action={action} className="flex flex-col gap-5 px-6 pt-7 pb-6">
        <AuthCardHeader
          title={`Sign in to ${SITE.name}`}
          description="Use the personal token an admin issued you."
          logo={<AuthLogo className="text-[15px] font-semibold">{SITE.name[0]}</AuthLogo>}
        />
        <input type="hidden" name="next" value={next} />
        <Field data-invalid={error ? true : undefined}>
          <FieldLabel htmlFor="token">Personal token</FieldLabel>
          <AuthPasswordInput
            id="token"
            name="token"
            placeholder="crf_…"
            autoComplete="off"
            spellCheck={false}
            autoFocus
            aria-invalid={error ? true : undefined}
            aria-describedby={error ? "token-error" : "token-help"}
          />
          {error ? (
            <FieldError id="token-error">{error}</FieldError>
          ) : (
            <FieldDescription id="token-help">It starts with crf_. Agents&apos; tokens can&apos;t sign in.</FieldDescription>
          )}
        </Field>
        <AuthSubmitButton pending={pending} pendingLabel="Checking…">
          Sign in
        </AuthSubmitButton>
      </form>
      <AuthCardFooter>No token? Ask a workspace admin to issue you one.</AuthCardFooter>
    </AuthCardShell>
  );
}
