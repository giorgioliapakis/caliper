"use client";

import { Collapsible as CollapsiblePrimitive } from "@base-ui/react/collapsible";

import { cn } from "@/lib/utils";

function Collapsible({ ...props }: CollapsiblePrimitive.Root.Props) {
  return <CollapsiblePrimitive.Root data-slot="collapsible" {...props} />;
}

function CollapsibleTrigger({ ...props }: CollapsiblePrimitive.Trigger.Props) {
  return <CollapsiblePrimitive.Trigger data-slot="collapsible-trigger" {...props} />;
}

/* Unstyled like shadcn's, plus an opt-in smooth reveal: pass `animated` to
 * get a height + fade transition driven by Base UI's --collapsible-panel-height
 * (0 on the starting/ending style frames), eased with ease-out-strong. */
function CollapsibleContent({
  className,
  animated = false,
  ...props
}: CollapsiblePrimitive.Panel.Props & {
  animated?: boolean;
}) {
  return (
    <CollapsiblePrimitive.Panel
      data-slot="collapsible-content"
      className={cn(
        animated &&
          `h-(--collapsible-panel-height) overflow-hidden transition-[height,opacity] duration-300 ease-out-strong
           data-starting-style:h-0 data-starting-style:opacity-0
           data-ending-style:h-0 data-ending-style:opacity-0 data-ending-style:duration-200`,
        className,
      )}
      {...props}
    />
  );
}

export { Collapsible, CollapsibleTrigger, CollapsibleContent };
