"use client";

import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowLeft01Icon, ArrowRight01Icon, MoreHorizontalIcon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { buttonVariants, type Button } from "@/components/ui/button";

/* Pagination — shadcn's parts. Pages are quiet pills that light up on hover;
 * the current page is a raised secondary pill. Numbers are tabular so the row
 * never shifts as you page through. */

function Pagination({ className, ...props }: React.ComponentProps<"nav">) {
  return (
    <nav
      role="navigation"
      aria-label="pagination"
      data-slot="pagination"
      className={cn("mx-auto flex w-full justify-center", className)}
      {...props}
    />
  );
}

function PaginationContent({ className, ...props }: React.ComponentProps<"ul">) {
  return (
    <ul data-slot="pagination-content" className={cn("flex flex-row items-center gap-0.5", className)} {...props} />
  );
}

function PaginationItem({ ...props }: React.ComponentProps<"li">) {
  return <li data-slot="pagination-item" {...props} />;
}

type PaginationLinkProps = {
  isActive?: boolean;
} & Pick<React.ComponentProps<typeof Button>, "size"> &
  useRender.ComponentProps<"a">;

/* A real `<a>` styled with our buttonVariants (so it keeps link semantics).
 * Swap in a router link with Base UI's `render` prop:
 * <PaginationLink render={<Link href="?page=2" />}>2</PaginationLink> */
function PaginationLink({ className, isActive, size = "icon", render, ...props }: PaginationLinkProps) {
  const linkProps: React.ComponentProps<"a"> & { "data-active"?: boolean } = {
    "aria-current": isActive ? "page" : undefined,
    "data-active": isActive,
    className: cn(
      buttonVariants({ variant: isActive ? "secondary" : "quiet", size }),
      "text-[13px] font-medium tabular-nums focus-visible:outline-none",
      "focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
      size?.startsWith("icon") && "min-w-8 rounded-full px-2",
      !isActive && "text-ink-2 hover:text-ink",
      isActive && "pointer-events-none",
      "aria-disabled:pointer-events-none aria-disabled:opacity-40",
      className,
    ),
  };
  return useRender({
    defaultTagName: "a",
    props: mergeProps<"a">(linkProps, props),
    render,
    state: {
      slot: "pagination-link",
    },
  });
}

function PaginationPrevious({
  className,
  text = "Previous",
  ...props
}: React.ComponentProps<typeof PaginationLink> & { text?: string }) {
  return (
    <PaginationLink
      aria-label="Go to previous page"
      size="sm"
      className={cn("h-8 gap-1 px-2.5 sm:pr-3", className)}
      {...props}
    >
      <HugeiconsIcon icon={ArrowLeft01Icon} size={14} strokeWidth={2} />
      <span className="hidden sm:block">{text}</span>
    </PaginationLink>
  );
}

function PaginationNext({
  className,
  text = "Next",
  ...props
}: React.ComponentProps<typeof PaginationLink> & { text?: string }) {
  return (
    <PaginationLink
      aria-label="Go to next page"
      size="sm"
      className={cn("h-8 gap-1 px-2.5 sm:pl-3", className)}
      {...props}
    >
      <span className="hidden sm:block">{text}</span>
      <HugeiconsIcon icon={ArrowRight01Icon} size={14} strokeWidth={2} />
    </PaginationLink>
  );
}

function PaginationEllipsis({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      aria-hidden
      data-slot="pagination-ellipsis"
      className={cn("flex size-8 items-center justify-center text-ink-3", className)}
      {...props}
    >
      <HugeiconsIcon icon={MoreHorizontalIcon} size={14} strokeWidth={2} />
      <span className="sr-only">More pages</span>
    </span>
  );
}

export {
  Pagination,
  PaginationContent,
  PaginationLink,
  PaginationItem,
  PaginationPrevious,
  PaginationNext,
  PaginationEllipsis,
};
