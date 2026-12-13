import * as React from "react";

import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * PAGE HEADER — the top of an app page
 *
 *   <PageHeader>
 *     <PageHeaderEyebrow>…breadcrumb or a small label…</PageHeaderEyebrow>
 *     <PageHeaderContent>
 *       <PageHeaderTitle>Good afternoon, Maya</PageHeaderTitle>
 *       <PageHeaderDescription>Saturday, Sep 26 · 3 shops open</PageHeaderDescription>
 *     </PageHeaderContent>
 *     <PageHeaderActions>…filters and buttons…</PageHeaderActions>
 *     <PageHeaderTabs><TabsList variant="line">…</TabsList></PageHeaderTabs>
 *   </PageHeader>
 *
 * A wrapping row: actions sit bottom-aligned to the right of the title
 * block while both fit, and drop underneath it (left-aligned) as soon as
 * they don't, so it adapts to any container, sidebar or not. Eyebrow and
 * tabs always take a full line. Every part is optional.
 * ───────────────────────────────────────────────────────── */

function PageHeader({ className, ...props }: React.ComponentProps<"header">) {
  return (
    <header
      data-slot="page-header"
      className={cn("flex w-full min-w-0 flex-wrap items-end justify-between gap-x-6 gap-y-3", className)}
      {...props}
    />
  );
}

function PageHeaderEyebrow({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="page-header-eyebrow"
      className={cn("-mb-1 flex min-w-0 basis-full items-center gap-2 text-[12.5px] text-ink-3", className)}
      {...props}
    />
  );
}

/* The title block. It keeps at least ~18rem before the actions wrap below. */
function PageHeaderContent({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="page-header-content"
      className={cn("flex min-w-[min(100%,18rem)] flex-1 flex-col gap-1", className)}
      {...props}
    />
  );
}

function PageHeaderTitle({ className, ...props }: React.ComponentProps<"h1">) {
  return (
    <h1
      data-slot="page-header-title"
      className={cn("text-[22px] leading-7 font-semibold tracking-[-0.02em] text-balance text-ink", className)}
      {...props}
    />
  );
}

function PageHeaderDescription({ className, ...props }: React.ComponentProps<"p">) {
  return (
    <p
      data-slot="page-header-description"
      className={cn("max-w-[72ch] text-[13px] leading-5 text-pretty text-ink-2", className)}
      {...props}
    />
  );
}

function PageHeaderActions({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="page-header-actions"
      className={cn("flex max-w-full min-w-0 flex-wrap items-center gap-2", className)}
      {...props}
    />
  );
}

/* Wrap a `<TabsList variant="line">` so its underline sits on a hairline
 * that spans the header's full width. */
function PageHeaderTabs({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="page-header-tabs"
      className={cn(
        "mt-2 min-w-0 basis-full overflow-x-auto shadow-[inset_0_-1px_0_var(--line)] scrollbar-none",
        className,
      )}
      {...props}
    />
  );
}

export default PageHeader;
export {
  PageHeader,
  PageHeaderEyebrow,
  PageHeaderContent,
  PageHeaderTitle, PageHeaderDescription, PageHeaderActions, PageHeaderTabs };
