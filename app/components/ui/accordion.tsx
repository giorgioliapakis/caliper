"use client";

import { Accordion as AccordionPrimitive } from "@base-ui/react/accordion";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

function Accordion({ className, ...props }: AccordionPrimitive.Root.Props) {
  return (
    <AccordionPrimitive.Root data-slot="accordion" className={cn("flex w-full flex-col", className)} {...props} />
  );
}

/* Hairline dividers between items, none after the last. */
function AccordionItem({ className, ...props }: AccordionPrimitive.Item.Props) {
  return (
    <AccordionPrimitive.Item
      data-slot="accordion-item"
      className={cn("border-b border-line last:border-b-0", className)}
      {...props}
    />
  );
}

function AccordionTrigger({ className, children, ...props }: AccordionPrimitive.Trigger.Props) {
  return (
    <AccordionPrimitive.Header className="flex">
      <AccordionPrimitive.Trigger
        data-slot="accordion-trigger"
        className={cn(
          `group/accordion-trigger flex flex-1 items-start justify-between gap-4 rounded-chip py-3 text-left
           text-[13px] leading-5 font-medium text-ink outline-none transition-colors duration-150
           focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-solid focus-visible:outline-brand
           disabled:pointer-events-none disabled:opacity-50 data-disabled:pointer-events-none data-disabled:opacity-50`,
          className,
        )}
        {...props}
      >
        {children}
        <HugeiconsIcon
          icon={ArrowDown01Icon}
          size={16}
          strokeWidth={2}
          aria-hidden
          data-slot="accordion-trigger-icon"
          className="pointer-events-none mt-0.5 shrink-0 text-ink-3 transition-[transform,color] duration-300 ease-out-strong
            group-hover/accordion-trigger:text-ink-2 group-data-panel-open/accordion-trigger:rotate-180
            group-data-panel-open/accordion-trigger:text-ink-2"
        />
      </AccordionPrimitive.Trigger>
    </AccordionPrimitive.Header>
  );
}

/* Height transitions off Base UI's --accordion-panel-height (0 on the
 * starting/ending style frames); the body fades in with it and out a touch faster. */
function AccordionContent({ className, children, ...props }: AccordionPrimitive.Panel.Props) {
  return (
    <AccordionPrimitive.Panel
      data-slot="accordion-content"
      className="group/accordion-content h-(--accordion-panel-height) overflow-hidden text-[13px] text-ink-2
        transition-[height] duration-300 ease-out-strong
        data-ending-style:h-0 data-ending-style:duration-200 data-starting-style:h-0"
      {...props}
    >
      <div
        className={cn(
          `pt-0 pb-3 leading-[1.55] transition-opacity duration-200 ease-out-strong
           group-data-open/accordion-content:animate-fade-in
           group-data-ending-style/accordion-content:opacity-0`,
          className,
        )}
      >
        {children}
      </div>
    </AccordionPrimitive.Panel>
  );
}

export { Accordion, AccordionItem, AccordionTrigger, AccordionContent };
