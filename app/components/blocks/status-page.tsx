import * as React from "react";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Alert02Icon, LockIcon, Search01Icon, Wrench01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { Status, type StatusTone } from "@/components/ui/status";

/* ─────────────────────────────────────────────────────────
 * STATUS PAGE — full-bleed 404 / 500 / 403 / maintenance
 *
 *   <StatusPage variant="not-found" path="scoop.to/flavors/mango-sorbet">
 *     <Button …>Back to overview</Button>
 *   </StatusPage>
 *
 * The illustration is built from the system, not clip-art: the stripes
 * backdrop fading out from the centre, the status code set huge in a faint
 * fading fill behind a window card, and a card bar that reads like the request
 * that failed (a status dot and the path). Every variant has default
 * copy; override any of code / title / description / path / tone / icon.
 * The one beat: the card rises in once on mount.
 * Fills the viewport by default (min-h-svh); pass a className to size it
 * inside a layout.
 * ───────────────────────────────────────────────────────── */

type StatusPageVariant = "not-found" | "error" | "forbidden" | "maintenance";

const PRESETS: Record<
  StatusPageVariant,
  { code: string; label: string; title: string; description: string; tone: StatusTone; icon: IconSvgElement }
> = {
  "not-found": {
    code: "404",
    label: "Not found",
    title: "We couldn't find that page",
    description: "The link may be old, or the page was moved. Check the address, or head back to somewhere familiar.",
    tone: "neutral",
    icon: Search01Icon,
  },
  error: {
    code: "500",
    label: "Server error",
    title: "Something went wrong on our side",
    description: "We've been notified and are looking into it. Try again in a moment; nothing you entered was lost.",
    tone: "red",
    icon: Alert02Icon,
  },
  forbidden: {
    code: "403",
    label: "No access",
    title: "You don't have access to this",
    description: "This area is limited to certain roles. Ask a workspace owner to invite you, or switch accounts.",
    tone: "orange",
    icon: LockIcon,
  },
  maintenance: {
    code: "503",
    label: "Maintenance",
    title: "Back in a few minutes",
    description: "We're doing scheduled maintenance. Your data is safe, and everything will be right where you left it.",
    tone: "orange",
    icon: Wrench01Icon,
  },
};

function StatusPage({
  variant = "not-found",
  code,
  label,
  title,
  description,
  path,
  tone,
  icon,
  meta,
  pulse,
  className,
  children,
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  variant?: StatusPageVariant;
  code?: string;
  /** short status next to the dot in the card bar ("Not found") */
  label?: string;
  title?: React.ReactNode;
  description?: React.ReactNode;
  /** what was requested; shown in the card bar */
  path?: string;
  tone?: StatusTone;
  icon?: IconSvgElement;
  /** small print under the actions: an error id, a status page link */
  meta?: React.ReactNode;
  /** pulse the status dot (live states like maintenance) */
  pulse?: boolean;
}) {
  const preset = PRESETS[variant];
  const resolved = {
    code: code ?? preset.code,
    label: label ?? preset.label,
    title: title ?? preset.title,
    description: description ?? preset.description,
    tone: tone ?? preset.tone,
    icon: icon ?? preset.icon,
  };

  return (
    <div
      data-slot="status-page"
      data-variant={variant}
      className={cn(
        "relative isolate flex min-h-svh w-full items-center justify-center overflow-hidden bg-page px-4 py-16",
        className,
      )}
      {...props}
    >
      {/* stripes, fading out toward the edges */}
      <div
        aria-hidden
        className="bg-stripes absolute inset-0 -z-10 [mask-image:radial-gradient(ellipse_60%_55%_at_50%_45%,black_20%,transparent_75%)]"
      />

      <div className="relative flex w-full max-w-[420px] flex-col items-center">
        {/* the code, set huge in a faint fill fading into the card */}
        <div
          aria-hidden
          /* style-ok: decorative display numerals, outside the UI type scale */
          className="pointer-events-none -mb-[46px] bg-linear-to-b from-line-strong to-transparent to-80% bg-clip-text text-[132px] leading-none font-semibold tracking-[-0.06em] text-transparent tabular-nums select-none sm:text-[160px]"
        >
          {resolved.code}
        </div>

        <div
          data-slot="status-page-card"
          className="relative w-full animate-fade-up overflow-hidden rounded-window bg-surface shadow-overlay"
        >
          <div className="flex items-center gap-2 border-b border-line bg-inset primitive-card-bar">
            <Status tone={resolved.tone} pulse={pulse ?? variant === "maintenance"} className="text-[12px]">
              {resolved.label}
            </Status>
            <span className="min-w-0 flex-1 truncate text-right font-mono text-[11.5px] text-ink-3 tabular-nums">
              {path ?? resolved.code}
            </span>
          </div>

          <div className="flex flex-col items-center gap-1 px-6 pt-6 pb-5 text-center">
            <span className="mb-2.5 flex size-8 items-center justify-center rounded-control bg-inset text-ink-2 shadow-hairline">
              <HugeiconsIcon icon={resolved.icon} size={15} strokeWidth={1.8} />
            </span>
            <h1 className="text-[15px] font-semibold tracking-[-0.01em] text-balance text-ink">{resolved.title}</h1>
            <p className="max-w-[34ch] text-[13px] leading-relaxed text-pretty text-ink-2">{resolved.description}</p>
            {children && (
              <div data-slot="status-page-actions" className="mt-4 flex flex-wrap items-center justify-center gap-2">
                {children}
              </div>
            )}
          </div>

          {meta && (
            <div className="border-t border-line primitive-card-footer text-center text-[11.5px] text-ink-3">{meta}</div>
          )}
        </div>
      </div>
    </div>
  );
}

export default StatusPage;
export { StatusPage };
export type { StatusPageVariant };
