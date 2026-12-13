"use client";

import { ScrollArea as ScrollAreaPrimitive } from "@base-ui/react/scroll-area";

import { cn } from "@/lib/utils";

/* Overlay scrollbar: a thin line-strong thumb that floats over the content,
 * fades in while hovering or scrolling (Base UI's data-hovering /
 * data-scrolling) and thickens slightly when you reach for it. */
function ScrollArea({ className, children, ...props }: ScrollAreaPrimitive.Root.Props) {
  return (
    <ScrollAreaPrimitive.Root data-slot="scroll-area" className={cn("relative", className)} {...props}>
      <ScrollAreaPrimitive.Viewport
        data-slot="scroll-area-viewport"
        className="size-full rounded-[inherit] outline-none transition-[box-shadow] duration-150
          focus-visible:shadow-[inset_0_0_0_1px_var(--brand),inset_0_0_0_3px_var(--brand-tint)]"
      >
        {children}
      </ScrollAreaPrimitive.Viewport>
      <ScrollBar />
      <ScrollAreaPrimitive.Corner />
    </ScrollAreaPrimitive.Root>
  );
}

function ScrollBar({ className, orientation = "vertical", ...props }: ScrollAreaPrimitive.Scrollbar.Props) {
  return (
    <ScrollAreaPrimitive.Scrollbar
      data-slot="scroll-area-scrollbar"
      data-orientation={orientation}
      orientation={orientation}
      className={cn(
        `group/scrollbar z-10 flex touch-none p-0.5 opacity-0 select-none
         transition-[opacity,width,height] duration-300 ease-out-strong
         data-hovering:opacity-100 data-hovering:duration-150 data-scrolling:opacity-100 data-scrolling:duration-150`,
        orientation === "vertical" && "h-full w-2 hover:w-2.5",
        orientation === "horizontal" && "h-2 flex-col hover:h-2.5",
        className,
      )}
      {...props}
    >
      <ScrollAreaPrimitive.Thumb
        data-slot="scroll-area-thumb"
        className="relative flex-1 rounded-full bg-line-strong transition-colors duration-150
          group-hover/scrollbar:bg-ink-3/50"
      />
    </ScrollAreaPrimitive.Scrollbar>
  );
}

export { ScrollArea, ScrollBar };
