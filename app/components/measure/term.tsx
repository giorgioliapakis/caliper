"use client";

import * as React from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { GLOSSARY, type GlossaryKey } from "@/lib/glossary";
import { cn } from "@/lib/utils";

/* A term with its plain-English definition on hover or focus: a dotted
 * underline, nothing louder. Use it where a statistical word first appears. */
function Term({
  k,
  definition,
  className,
  children,
}: {
  k?: GlossaryKey;
  definition?: React.ReactNode;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <span
            tabIndex={0}
            className={cn(
              "cursor-help underline decoration-line-strong decoration-dotted underline-offset-[3px] outline-none focus-visible:rounded-[4px] focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
              className,
            )}
          />
        }
      >
        {children}
      </TooltipTrigger>
      <TooltipContent className="font-normal">{definition ?? (k ? GLOSSARY[k] : null)}</TooltipContent>
    </Tooltip>
  );
}

export { Term };
