"use client";

import { Radio as RadioPrimitive } from "@base-ui/react/radio";
import { RadioGroup as RadioGroupPrimitive } from "@base-ui/react/radio-group";

import { cn } from "@/lib/utils";

function RadioGroup({ className, ...props }: RadioGroupPrimitive.Props) {
  return <RadioGroupPrimitive data-slot="radio-group" className={cn("grid gap-2.5", className)} {...props} />;
}

/* ApprovalCard's radio: an inset-ringed circle that fills with ink, with a
 * small canvas dot scaling in at the centre. */
function RadioGroupItem({ className, ...props }: RadioPrimitive.Root.Props) {
  return (
    <RadioPrimitive.Root
      data-slot="radio-group-item"
      className={cn(
        `group/radio-group-item peer relative flex aspect-square size-4 shrink-0 items-center justify-center rounded-full outline-none
         inset-ring-[1.5px] inset-ring-line-strong
         transition-[background-color,box-shadow,scale] duration-150 ease-out
         not-data-disabled:active:scale-[0.9]
         data-checked:bg-ink data-checked:inset-ring-ink
         focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand focus-visible:outline-solid
         aria-invalid:ring-[3px] aria-invalid:ring-red-tint aria-invalid:inset-ring-red
         data-disabled:cursor-not-allowed data-disabled:opacity-50
         after:absolute after:-inset-1.5 after:content-['']`,
        className,
      )}
      {...props}
    >
      <RadioPrimitive.Indicator
        keepMounted
        data-slot="radio-group-indicator"
        className="size-1.5 rounded-full bg-canvas transition-[scale] duration-200 ease-out-strong data-unchecked:scale-0"
      />
    </RadioPrimitive.Root>
  );
}

export { RadioGroup, RadioGroupItem };
