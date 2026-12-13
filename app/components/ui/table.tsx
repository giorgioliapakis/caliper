"use client";

import * as React from "react";

import { cn } from "@/lib/utils";

/* Beautiful UI's data table (see FilterTable): grid-line borders between
 * rows and columns, a quiet 12.5px header in ink-2, 13px cells, an instant
 * bg-hover row highlight and a brand-tint selected row. Same parts as
 * shadcn; wrap it in a `rounded-card bg-surface shadow-card` for the framed look. */
function Table({ className, ...props }: React.ComponentProps<"table">) {
  return (
    <div data-slot="table-container" className="relative w-full overflow-x-auto">
      <table
        data-slot="table"
        className={cn("w-full caption-bottom border-collapse text-[13px] text-ink", className)}
        {...props}
      />
    </div>
  );
}

function TableHeader({ className, ...props }: React.ComponentProps<"thead">) {
  return (
    <thead
      data-slot="table-header"
      className={cn("[&_tr]:border-b [&_tr]:hover:bg-transparent", className)}
      {...props}
    />
  );
}

function TableBody({ className, ...props }: React.ComponentProps<"tbody">) {
  return (
    <tbody
      data-slot="table-body"
      className={cn("[&_tr:last-child]:border-0", className)}
      {...props}
    />
  );
}

function TableFooter({ className, ...props }: React.ComponentProps<"tfoot">) {
  return (
    <tfoot
      data-slot="table-footer"
      className={cn(
        "border-t border-[var(--grid-line)] bg-inset/60 font-medium [&>tr]:last:border-b-0 [&_tr]:hover:bg-transparent",
        className,
      )}
      {...props}
    />
  );
}

function TableRow({ className, ...props }: React.ComponentProps<"tr">) {
  return (
    <tr
      data-slot="table-row"
      className={cn(
        "border-b border-[var(--grid-line)] transition-colors duration-100",
        "[@media(hover:hover)]:hover:bg-hover has-aria-expanded:bg-hover",
        "data-[state=selected]:bg-brand-tint/50 [@media(hover:hover)]:data-[state=selected]:hover:bg-brand-tint/70",
        className,
      )}
      {...props}
    />
  );
}

function TableHead({ className, ...props }: React.ComponentProps<"th">) {
  return (
    <th
      data-slot="table-head"
      className={cn(
        "h-9 border-r border-[var(--grid-line)] px-3 text-left align-middle text-[12.5px] font-medium whitespace-nowrap text-ink-2 last:border-r-0",
        "[&:has([role=checkbox])]:w-9 [&:has([role=checkbox])]:pr-0",
        className,
      )}
      {...props}
    />
  );
}

function TableCell({ className, ...props }: React.ComponentProps<"td">) {
  return (
    <td
      data-slot="table-cell"
      className={cn(
        "border-r border-[var(--grid-line)] px-3 py-2 align-middle whitespace-nowrap last:border-r-0",
        "[&:has([role=checkbox])]:pr-0",
        className,
      )}
      {...props}
    />
  );
}

function TableCaption({ className, ...props }: React.ComponentProps<"caption">) {
  return (
    <caption
      data-slot="table-caption"
      className={cn("mt-3 text-[12px] text-ink-3", className)}
      {...props}
    />
  );
}

export {
  Table,
  TableHeader,
  TableBody,
  TableFooter,
  TableHead,
  TableRow,
  TableCell,
  TableCaption,
};
