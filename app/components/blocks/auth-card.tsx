"use client";

import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  ArrowLeft01Icon,
  GithubIcon,
  GoogleIcon,
  IceCream02Icon,
  Mail01Icon,
  Tick02Icon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel, FieldSeparator } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { InputOTP, InputOTPGroup, InputOTPSeparator, InputOTPSlot } from "@/components/ui/input-otp";
import { Spinner } from "@/components/ui/spinner";

/* ─────────────────────────────────────────────────────────
 * AUTH CARD — sign in, sign up, forgot password, verify code
 *
 *   <AuthCard defaultView="sign-in" />             self-contained flow
 *   <AuthCard view={view} onViewChange={setView} />  controlled
 *   <AuthCard onSubmit={async (view, data) => …} /> real auth
 *
 * Flow: sign in / sign up → verify (6-digit code) → done;
 * forgot password → "check your inbox". Submits show a pending state; with
 * no `onSubmit` they're simulated (900ms) so the block demos on its own.
 *
 * The one crafted beat is the step swap: the card morphs its height to the
 * next step (ResizeObserver + a 280ms height transition) while the content
 * cross-fades, so switching steps feels like one surface, not a page load.
 * Validation messages grow the card through the same morph.
 *
 * Parts are exported for custom layouts: AuthCardShell, AuthCardHeader,
 * AuthSocialButtons (any `providers`), AuthDivider, AuthPasswordInput,
 * AuthSubmitButton, AuthResendButton, AuthCardFooter, AuthLink (a button, or
 * a route via `render={<Link href="/sign-up" />}`).
 * ───────────────────────────────────────────────────────── */

export type AuthView = "sign-in" | "sign-up" | "forgot-password" | "verify";

export type AuthSubmitData = { name?: string; email?: string; password?: string; code?: string; provider?: string };

type Step = AuthView | "reset-sent" | "done";

const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

/* ── parts ─────────────────────────────────────────────── */

function AuthLogo({ className, children, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      data-slot="auth-logo"
      className={cn("flex size-9 shrink-0 items-center justify-center rounded-card bg-ink text-canvas", className)}
      {...props}
    >
      {children ?? <HugeiconsIcon icon={IceCream02Icon} size={18} strokeWidth={1.8} />}
    </span>
  );
}

/* The card frame; its height follows its content with a transition. */
function AuthCardShell({ className, children, ...props }: React.ComponentProps<"div">) {
  const innerRef = React.useRef<HTMLDivElement>(null);
  const [height, setHeight] = React.useState<number>();

  React.useEffect(() => {
    const inner = innerRef.current;
    if (!inner) return;
    const observer = new ResizeObserver(([entry]) => setHeight(entry?.borderBoxSize[0]?.blockSize));
    observer.observe(inner);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      data-slot="auth-card"
      className={cn(
        `w-full max-w-[380px] overflow-hidden rounded-window bg-surface text-[13px] text-ink shadow-overlay
         transition-[height] duration-[280ms] ease-out-strong`,
        className,
      )}
      style={{ height }}
      {...props}
    >
      <div ref={innerRef}>{children}</div>
    </div>
  );
}

function AuthCardHeader({
  title,
  description,
  logo = <AuthLogo />,
  headingLevel = "h1",
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  title: React.ReactNode;
  description?: React.ReactNode;
  /** pass `null` to hide */
  logo?: React.ReactNode;
  /** the card is usually the page's main heading; use h2 when it isn't */
  headingLevel?: "h1" | "h2" | "h3";
}) {
  const Heading = headingLevel;
  return (
    <div data-slot="auth-card-header" className={cn("flex flex-col items-center gap-1 text-center", className)} {...props}>
      {logo && <div className="mb-3">{logo}</div>}
      <Heading className="text-[15px] font-semibold tracking-[-0.01em] text-balance text-ink">{title}</Heading>
      {description && <p className="max-w-[30ch] text-[13px] leading-relaxed text-pretty text-ink-2">{description}</p>}
    </div>
  );
}

export type AuthProvider = {
  id: string;
  label: string;
  /** a Hugeicon, or any node (e.g. a brand SVG) */
  icon: IconSvgElement | React.ReactNode;
  /** accessible name; defaults to "Continue with {label}" */
  ariaLabel?: string;
};

const DEFAULT_PROVIDERS: AuthProvider[] = [
  { id: "google", label: "Google", icon: GoogleIcon },
  { id: "github", label: "GitHub", icon: GithubIcon },
];

const isIconSvg = (icon: AuthProvider["icon"]): icon is IconSvgElement => Array.isArray(icon);

/* One row of secondary buttons; one provider spans the row, two or more
 * share it (three or more wrap in pairs). */
function AuthSocialButtons({
  providers = DEFAULT_PROVIDERS,
  pending,
  onSelect,
  disabled,
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "onSelect"> & {
  providers?: AuthProvider[];
  /** provider id currently pending, shows its spinner */
  pending?: string | null;
  onSelect?: (provider: string) => void;
  disabled?: boolean;
}) {
  return (
    <div
      data-slot="auth-social"
      className={cn("grid gap-2", providers.length > 1 && "grid-cols-2", className)}
      {...props}
    >
      {providers.map((provider) => (
        <Button
          key={provider.id}
          type="button"
          variant="secondary"
          className="w-full"
          disabled={disabled || !!pending}
          onClick={() => onSelect?.(provider.id)}
          aria-label={provider.ariaLabel ?? `Continue with ${provider.label}`}
        >
          {pending === provider.id ? (
            <Spinner className="size-4" />
          ) : isIconSvg(provider.icon) ? (
            <HugeiconsIcon icon={provider.icon} strokeWidth={1.8} />
          ) : (
            provider.icon
          )}
          {provider.label}
        </Button>
      ))}
    </div>
  );
}

function AuthDivider({ children = "or", ...props }: React.ComponentProps<typeof FieldSeparator>) {
  return (
    <FieldSeparator data-slot="auth-divider" {...props}>
      {children}
    </FieldSeparator>
  );
}

/* Inline text action ("Forgot password?", "Sign up"): ink, underline on hover.
 * A button by default; `render={<Link href="/sign-up" />}` makes it a route. */
function AuthLink({ className, render, ...props }: useRender.ComponentProps<"button">) {
  return useRender({
    defaultTagName: "button",
    render,
    props: mergeProps<"button">(
      {
        className: cn(
          `rounded-chip font-medium text-ink underline-offset-4 outline-none hover:underline disabled:opacity-50
           focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand`,
          className,
        ),
        ...(render ? {} : { type: "button" as const }),
      },
      props,
    ),
    state: { slot: "auth-link" },
  });
}

function AuthPasswordInput({
  className,
  ...props
}: Omit<React.ComponentProps<typeof InputGroupInput>, "type">) {
  const [visible, setVisible] = React.useState(false);
  return (
    <InputGroup className={className}>
      <InputGroupInput type={visible ? "text" : "password"} {...props} />
      <InputGroupAddon align="inline-end">
        <InputGroupButton
          size="icon-xs"
          aria-label={visible ? "Hide password" : "Show password"}
          aria-pressed={visible}
          onClick={() => setVisible((v) => !v)}
        >
          <HugeiconsIcon icon={visible ? ViewOffSlashIcon : ViewIcon} strokeWidth={1.8} />
        </InputGroupButton>
      </InputGroupAddon>
    </InputGroup>
  );
}

function AuthCardFooter({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="auth-card-footer"
      className={cn(
        "flex items-center justify-center gap-1 border-t border-line bg-inset px-6 py-3 text-center text-[12.5px] text-ink-2",
        className,
      )}
      {...props}
    />
  );
}

/* Full-width primary submit; swaps to `pendingLabel` with a spinner while pending. */
function AuthSubmitButton({
  pending = false,
  pendingLabel,
  children,
  className,
  ...props
}: Omit<React.ComponentProps<typeof Button>, "loading"> & { pending?: boolean; pendingLabel?: React.ReactNode }) {
  return (
    <Button type="submit" variant="primary" className={cn("w-full", className)} loading={pending} {...props}>
      {pending && pendingLabel ? pendingLabel : children}
    </Button>
  );
}

/* ── the flow ──────────────────────────────────────────── */

type AuthCopy = Record<Step, { title: string; description: React.ReactNode }>;

const defaultCopy = (appName: string): AuthCopy => ({
  "sign-in": { title: `Sign in to ${appName}`, description: "Welcome back. Pick up where you left off." },
  "sign-up": { title: "Create your account", description: "Everything your team needs, in one place." },
  "forgot-password": { title: "Reset your password", description: "We'll email you a link to choose a new one." },
  "reset-sent": { title: "Check your inbox", description: "" },
  verify: { title: "Enter your code", description: "" },
  done: { title: "You're in", description: "Taking you to your dashboard." },
});

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

function AuthCard({
  view,
  defaultView = "sign-in",
  onViewChange,
  onSubmit,
  onComplete,
  appName = "Creamery Ops",
  logo: brandLogo,
  copy: copyOverrides,
  defaultEmail = "",
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "onSubmit"> & {
  /** shown in titles and footers ("Sign in to …") */
  appName?: string;
  /** replaces the default mark in the header */
  logo?: React.ReactNode;
  /** per-step title/description overrides */
  copy?: Partial<Record<Step, Partial<AuthCopy[Step]>>>;
  defaultEmail?: string;
  /** called once the flow reaches "You're in" (e.g. router.push("/")) */
  onComplete?: () => void;
  view?: AuthView;
  defaultView?: AuthView;
  onViewChange?: (view: AuthView) => void;
  /** do the real work; throw an Error to show its message. Omit to simulate. */
  onSubmit?: (view: AuthView, data: AuthSubmitData) => Promise<void> | void;
}) {
  const [internalStep, setInternalStep] = React.useState<Step>(defaultView);
  /* a controlled `view` wins, except for the sub-steps it can't express */
  const [trackedView, setTrackedView] = React.useState(view);
  if (view !== undefined && view !== trackedView) {
    setTrackedView(view);
    setInternalStep(view);
  }
  const step = internalStep;

  const [email, setEmail] = React.useState(defaultEmail);
  const [pending, setPending] = React.useState<string | null>(null);
  const [errors, setErrors] = React.useState<Record<string, string>>({});
  const bodyRef = React.useRef<HTMLDivElement>(null);
  const moveFocus = React.useRef(false);

  const go = (next: Step) => {
    moveFocus.current = true;
    setErrors({});
    setPending(null);
    setInternalStep(next);
    if (next === "done") onComplete?.();
    if (next === "sign-in" || next === "sign-up" || next === "forgot-password" || next === "verify") {
      setTrackedView(next);
      onViewChange?.(next);
    }
  };

  /* after a user-initiated swap, focus the first control of the new step */
  React.useEffect(() => {
    if (!moveFocus.current) return;
    moveFocus.current = false;
    bodyRef.current?.querySelector<HTMLElement>("input, button[type=submit]")?.focus({ preventScroll: true });
  }, [step]);

  const run = async (key: string, current: AuthView, data: AuthSubmitData, next: Step) => {
    setPending(key);
    setErrors({});
    try {
      if (onSubmit) await onSubmit(current, data);
      else await wait(900);
      go(next);
    } catch (error) {
      setPending(null);
      setErrors({ form: error instanceof Error ? error.message : "Something went wrong. Try again." });
    }
  };

  const submitCredentials = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const data = Object.fromEntries(form.entries()) as Record<string, string>;
    const next: Record<string, string> = {};
    if (step === "sign-up" && !data.name?.trim()) next.name = "Add your name so your team knows who you are.";
    if (!EMAIL.test(data.email ?? "")) next.email = "Enter a valid email address.";
    if (step !== "forgot-password") {
      if (!data.password) next.password = "Enter your password.";
      else if (step === "sign-up" && data.password.length < 8) next.password = "Use at least 8 characters.";
    }
    setErrors(next);
    if (Object.keys(next).length) {
      bodyRef.current?.querySelector<HTMLElement>("[aria-invalid=true]")?.focus();
      return;
    }
    setEmail(data.email ?? "");
    const current = step as AuthView;
    run("submit", current, data, current === "forgot-password" ? "reset-sent" : "verify");
  };

  const copy = { ...defaultCopy(appName)[step], ...copyOverrides?.[step] };
  const description =
    step === "verify" ? (
      <>
        We sent a 6-digit code to <span className="font-medium text-ink">{email}</span>.
      </>
    ) : step === "reset-sent" ? (
      <>
        A reset link is on its way to <span className="font-medium text-ink">{email}</span>. It expires in 30 minutes.
      </>
    ) : (
      copy.description
    );
  const logo =
    step === "reset-sent" ? (
      <span className="flex size-9 items-center justify-center rounded-card bg-inset text-ink-2 shadow-hairline">
        <HugeiconsIcon icon={Mail01Icon} size={17} strokeWidth={1.8} />
      </span>
    ) : step === "done" ? (
      <span className="flex size-9 animate-pop-in items-center justify-center rounded-card bg-ink text-canvas">
        <HugeiconsIcon icon={Tick02Icon} size={18} strokeWidth={2.2} />
      </span>
    ) : (
      (brandLogo ?? <AuthLogo />)
    );

  const social = (
    <>
      <AuthSocialButtons
        pending={pending?.startsWith("provider:") ? pending.slice(9) : null}
        disabled={!!pending}
        onSelect={(provider) => run(`provider:${provider}`, step as AuthView, { provider }, "done")}
      />
      <AuthDivider />
    </>
  );

  return (
    <AuthCardShell className={className} {...props}>
      <div key={step} ref={bodyRef} data-step={step} className="animate-fade-in">
        <div className="flex flex-col gap-5 px-6 pt-7 pb-6">
          <AuthCardHeader title={copy.title} description={description} logo={logo} />

          {(step === "sign-in" || step === "sign-up" || step === "forgot-password") && (
            <form noValidate onSubmit={submitCredentials}>
              <fieldset disabled={!!pending} className="flex min-w-0 flex-col gap-4">
                {step !== "forgot-password" && social}
                <FieldGroup className="gap-3.5">
                  {step === "sign-up" && (
                    <Field data-invalid={!!errors.name || undefined}>
                      <FieldLabel htmlFor="auth-name">Name</FieldLabel>
                      <Input
                        id="auth-name"
                        name="name"
                        autoComplete="name"
                        placeholder="Your name"
                        aria-invalid={!!errors.name || undefined}
                      />
                      <FieldError>{errors.name}</FieldError>
                    </Field>
                  )}
                  <Field data-invalid={!!errors.email || undefined}>
                    <FieldLabel htmlFor="auth-email">{step === "sign-up" ? "Work email" : "Email"}</FieldLabel>
                    <Input
                      id="auth-email"
                      name="email"
                      type="email"
                      autoComplete="email"
                      defaultValue={step === "sign-up" ? "" : email}
                      placeholder="you@company.com"
                      aria-invalid={!!errors.email || undefined}
                    />
                    <FieldError>{errors.email}</FieldError>
                  </Field>
                  {step !== "forgot-password" && (
                    <Field data-invalid={!!errors.password || undefined}>
                      <div className="flex items-baseline justify-between gap-2">
                        <FieldLabel htmlFor="auth-password">Password</FieldLabel>
                        {step === "sign-in" && (
                          <AuthLink className="text-[12px] font-normal text-ink-2" onClick={() => go("forgot-password")}>
                            Forgot password?
                          </AuthLink>
                        )}
                      </div>
                      <AuthPasswordInput
                        id="auth-password"
                        name="password"
                        autoComplete={step === "sign-up" ? "new-password" : "current-password"}
                        placeholder={step === "sign-up" ? "8+ characters" : "••••••••"}
                        aria-invalid={!!errors.password || undefined}
                      />
                      <FieldError>{errors.password}</FieldError>
                    </Field>
                  )}
                </FieldGroup>
                {errors.form && <FieldError>{errors.form}</FieldError>}
                <AuthSubmitButton
                  pending={pending === "submit"}
                  pendingLabel={
                    step === "sign-in" ? "Signing in…" : step === "sign-up" ? "Creating account…" : "Sending link…"
                  }
                >
                  {step === "sign-in" ? "Sign in" : step === "sign-up" ? "Create account" : "Send reset link"}
                </AuthSubmitButton>
                {step === "sign-up" && (
                  <FieldDescription className="text-center text-[11.5px] text-ink-3">
                    By continuing you agree to the <a href="#terms">Terms</a> and <a href="#privacy">Privacy Policy</a>.
                  </FieldDescription>
                )}
              </fieldset>
            </form>
          )}

          {step === "verify" && (
            <VerifyStep
              pending={pending === "submit"}
              error={errors.code ?? errors.form}
              onComplete={(code) => {
                if (code === "000000") {
                  setErrors({ code: "That code didn't match. Try again." });
                  return;
                }
                run("submit", "verify", { email, code }, "done");
              }}
              onEdit={() => setErrors({})}
            />
          )}

          {step === "reset-sent" && (
            <div className="flex flex-col gap-2">
              <Button type="button" variant="primary" className="w-full" onClick={() => go("sign-in")}>
                Back to sign in
              </Button>
              <AuthResendButton label="Resend link" />
            </div>
          )}

          {step === "done" && (
            <Button type="button" variant="secondary" className="w-full" onClick={() => go("sign-in")}>
              Sign out
            </Button>
          )}
        </div>

        {step === "sign-in" && (
          <AuthCardFooter>
            New to {appName}?
            <AuthLink onClick={() => go("sign-up")}>Create an account</AuthLink>
          </AuthCardFooter>
        )}
        {step === "sign-up" && (
          <AuthCardFooter>
            Already have an account?
            <AuthLink onClick={() => go("sign-in")}>Sign in</AuthLink>
          </AuthCardFooter>
        )}
        {(step === "forgot-password" || step === "verify") && (
          <AuthCardFooter>
            <AuthLink className="inline-flex items-center gap-1 font-normal text-ink-2" onClick={() => go("sign-in")}>
              <HugeiconsIcon icon={ArrowLeft01Icon} size={14} strokeWidth={2} />
              Back to sign in
            </AuthLink>
          </AuthCardFooter>
        )}
      </div>
    </AuthCardShell>
  );
}

/* "Resend" with a cooldown. `onResend` may be async; the cooldown starts once it resolves. */
function AuthResendButton({
  label = "Resend code",
  seconds = 30,
  onResend,
  className,
}: {
  label?: React.ReactNode;
  seconds?: number;
  onResend?: () => void | Promise<void>;
  className?: string;
}) {
  const [left, setLeft] = React.useState(0);
  const [sending, setSending] = React.useState(false);
  React.useEffect(() => {
    if (left <= 0) return;
    const timer = window.setTimeout(() => setLeft((n) => n - 1), 1000);
    return () => window.clearTimeout(timer);
  }, [left]);

  const resend = async () => {
    setSending(true);
    try {
      await onResend?.();
      setLeft(seconds);
    } finally {
      setSending(false);
    }
  };

  return (
    <Button
      type="button"
      variant="quiet"
      size="sm"
      className={cn("mx-auto text-ink-2", className)}
      disabled={left > 0}
      loading={sending}
      onClick={resend}
    >
      {left > 0 ? (
        <span className="tabular-nums">
          Sent · resend in 0:{String(left).padStart(2, "0")}
        </span>
      ) : (
        label
      )}
    </Button>
  );
}

function VerifyStep({
  pending,
  error,
  onComplete,
  onEdit,
}: {
  pending: boolean;
  error?: string;
  onComplete: (code: string) => void;
  onEdit: () => void;
}) {
  const [code, setCode] = React.useState("");
  const invalid = !!error || undefined;

  return (
    <form
      className="flex flex-col items-center gap-4"
      onSubmit={(event) => {
        event.preventDefault();
        if (code.length === 6) onComplete(code);
      }}
    >
      <InputOTP
        maxLength={6}
        value={code}
        disabled={pending}
        onChange={(value) => {
          setCode(value);
          if (error) onEdit();
        }}
        onComplete={onComplete}
        aria-label="Verification code"
        aria-invalid={invalid}
        containerClassName="justify-center"
      >
        <InputOTPGroup>
          {[0, 1, 2].map((i) => (
            <InputOTPSlot key={i} index={i} aria-invalid={invalid} />
          ))}
        </InputOTPGroup>
        <InputOTPSeparator />
        <InputOTPGroup>
          {[3, 4, 5].map((i) => (
            <InputOTPSlot key={i} index={i} aria-invalid={invalid} />
          ))}
        </InputOTPGroup>
      </InputOTP>
      {error && <FieldError className="-mt-1 text-center">{error}</FieldError>}
      <AuthSubmitButton pending={pending} pendingLabel="Verifying…">
        Verify
      </AuthSubmitButton>
      <AuthResendButton />
    </form>
  );
}

export default AuthCard;
export {
  AuthCard,
  AuthCardShell,
  AuthCardHeader,
  AuthCardFooter,
  AuthSocialButtons,
  AuthDivider,
  AuthPasswordInput,
  AuthSubmitButton,
  AuthResendButton,
  AuthLink,
  AuthLogo,
};
