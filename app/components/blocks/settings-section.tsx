"use client";

import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";

import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

/* ─────────────────────────────────────────────────────────
 * SETTINGS SECTION — the settings-page rhythm
 *
 *   <SettingsSection title="Store profile" description="Shown on receipts…">
 *     <SettingsCard render={<form onSubmit={save} />}>
 *       <SettingsRow label="Daily digest" description="…" htmlFor="digest">
 *         <Switch id="digest" />
 *       </SettingsRow>
 *       <SettingsCardContent>…any FieldGroup…</SettingsCardContent>
 *       <SettingsSaveFooter dirty={isDirty} saving={isSubmitting} onDiscard={reset} />
 *     </SettingsCard>
 *   </SettingsSection>
 *
 * Copy sits in a 240px left column and the card on the right once the
 * section is wider than ~672px (its own width, not the viewport); narrower,
 * they stack. `layout="stacked"` always stacks, for full-width content like
 * a members table. Sections divide themselves with a hairline.
 * SettingsSaveFooter is the Save/Discard bar that only exists while the form
 * is dirty; SettingsFooter is the always-there footer for custom actions.
 * Rows put the control beside the label and wrap it underneath when the
 * card gets too narrow for both.
 * The one beat: the footer hint fades in when there's something to save.
 * ───────────────────────────────────────────────────────── */

function SettingsSection({
  title,
  description,
  aside,
  layout = "split",
  className,
  children,
  ...props
}: Omit<React.ComponentProps<"section">, "title"> & {
  title: React.ReactNode;
  description?: React.ReactNode;
  /** extra content under the description (a link, a plan badge) */
  aside?: React.ReactNode;
  /** "split" puts copy beside the card when there's room; "stacked" always puts it above */
  layout?: "split" | "stacked";
}) {
  const headingId = React.useId();
  return (
    <section
      data-slot="settings-section"
      aria-labelledby={headingId}
      className={cn(
        "@container/settings-section border-b border-line py-7 first:pt-2 last:border-b-0 last:pb-2",
        className,
      )}
      {...props}
    >
      <div
        className={cn(
          "grid gap-4",
          layout === "split" && "@2xl/settings-section:grid-cols-[240px_minmax(0,1fr)] @2xl/settings-section:gap-8",
        )}
      >
        <div data-slot="settings-section-header" className="flex min-w-0 flex-col gap-1">
          <h2 id={headingId} className="text-[14px] font-medium text-ink">
            {title}
          </h2>
          {description && <p className="text-[12.5px] leading-relaxed text-pretty text-ink-3">{description}</p>}
          {aside && <div className="mt-2 flex flex-wrap items-center gap-2">{aside}</div>}
        </div>
        <div data-slot="settings-section-content" className="flex min-w-0 flex-col gap-4">
          {children}
        </div>
      </div>
    </section>
  );
}

/* The form card. Render it as a <form> with `render={<form onSubmit={…} />}`. */
function SettingsCard({ className, render, ...props }: useRender.ComponentProps<"div">) {
  return useRender({
    defaultTagName: "div",
    props: mergeProps<"div">(
      {
        className: cn(
          "@container/settings-card flex flex-col overflow-hidden rounded-card bg-surface text-[13px] text-ink shadow-card",
          className,
        ),
      },
      props,
    ),
    render,
    state: { slot: "settings-card" },
  });
}

/* Free-form body for field groups, radio cards, sliders. */
function SettingsCardContent({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="settings-card-content"
      className={cn(
        "primitive-card-pad py-4 [[data-slot=settings-row]+&]:border-t [[data-slot=settings-row]+&]:border-line",
        className,
      )}
      {...props}
    />
  );
}

/* Label + description on the left, a control on the right. Consecutive rows
 * share a hairline; the control wraps below when there isn't room. */
function SettingsRow({
  label,
  description,
  htmlFor,
  className,
  children,
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  label: React.ReactNode;
  description?: React.ReactNode;
  /** id of the control, so clicking the label focuses/toggles it */
  htmlFor?: string;
}) {
  const Label = htmlFor ? "label" : "div";
  return (
    <div
      data-slot="settings-row"
      className={cn(
        `flex flex-wrap items-center justify-between gap-x-4 gap-y-2.5 px-3 py-3
         [[data-slot=settings-row]+&]:border-t [[data-slot=settings-row]+&]:border-line
         [[data-slot=settings-card-content]+&]:border-t [[data-slot=settings-card-content]+&]:border-line`,
        className,
      )}
      {...props}
    >
      <div className="flex min-w-0 flex-[1_1_10rem] flex-col gap-0.5">
        <Label htmlFor={htmlFor} className="w-fit text-[13px] leading-5 font-medium text-ink">
          {label}
        </Label>
        {description && <p className="text-[12.5px] leading-normal text-pretty text-ink-2">{description}</p>}
      </div>
      {children && <div className="flex max-w-full shrink-0 items-center gap-2">{children}</div>}
    </div>
  );
}

function SettingsFooter({
  hint,
  className,
  children,
  ...props
}: React.ComponentProps<"div"> & {
  /** quiet status on the left ("Unsaved changes", "Saved 2 min ago"); fades in and out */
  hint?: React.ReactNode;
}) {
  /* keep the last text hint around so it can fade out instead of vanishing */
  const text = typeof hint === "string" || typeof hint === "number" ? hint : null;
  const [shown, setShown] = React.useState(text);
  if (hint && text !== shown) setShown(text);

  return (
    <div
      data-slot="settings-footer"
      className={cn(
        "mt-auto flex items-center justify-end gap-2 border-t border-line bg-inset primitive-card-footer",
        className,
      )}
      {...props}
    >
      <span
        aria-live="polite"
        aria-hidden={!hint}
        data-visible={!!hint}
        className="mr-auto min-w-0 truncate pl-1 text-[12px] text-ink-3 opacity-0 transition-opacity duration-150 data-[visible=true]:opacity-100"
      >
        {hint || shown}
      </span>
      {children}
    </div>
  );
}

/* Save / Discard for a SettingsCard rendered as a <form>. The bar only exists
 * while there is something to save: it opens with a height morph when the form
 * turns dirty and folds away after saving or discarding. */
function SettingsSaveFooter({
  dirty,
  saving = false,
  onDiscard,
  saveLabel = "Save",
  hint = "Unsaved changes",
  disabled = false,
}: {
  /** the form has unsaved changes */
  dirty: boolean;
  /** a save is in flight */
  saving?: boolean;
  onDiscard: () => void;
  saveLabel?: React.ReactNode;
  hint?: React.ReactNode;
  /** submit is blocked (e.g. the form is invalid) */
  disabled?: boolean;
}) {
  const open = dirty || saving;
  return (
    <div
      data-slot="settings-save-footer"
      data-open={open}
      inert={!open}
      className="mt-auto grid transition-[grid-template-rows,opacity] ease-out-strong data-[open=false]:grid-rows-[0fr] data-[open=false]:opacity-0 data-[open=false]:duration-150 data-[open=true]:grid-rows-[1fr] data-[open=true]:opacity-100 data-[open=true]:duration-220"
    >
      <div className="min-h-0 overflow-hidden">
        <SettingsFooter hint={open ? hint : null}>
          <Button type="button" size="sm" variant="quiet" disabled={saving} onClick={onDiscard}>
            Discard
          </Button>
          <Button type="submit" size="sm" variant="primary" loading={saving} disabled={disabled}>
            {saveLabel}
          </Button>
        </SettingsFooter>
      </div>
    </div>
  );
}

export default SettingsSection;
export { SettingsSection, SettingsCard, SettingsCardContent, SettingsRow, SettingsFooter, SettingsSaveFooter };
