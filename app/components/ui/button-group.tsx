import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";
import { Separator } from "@/components/ui/separator";

/* Joins buttons, inputs and text into one control. Inner corners go square;
 * the outer ends keep the pill. Each child's hairline ring overlaps its
 * neighbour's edge, so seams stay a single 1px line without borders. */
const buttonGroupVariants = cva(
  `flex w-fit items-stretch has-[>[data-slot=button-group]]:gap-2
   [&>*]:focus-visible:relative [&>*]:focus-visible:z-10 [&>*]:active:scale-100
   [&>[data-slot=select-trigger]:not([class*='w-'])]:w-fit [&>input]:flex-1
   has-[select[aria-hidden=true]:last-child]:[&>[data-slot=select-trigger]:last-of-type]:rounded-r-full`,
  {
    variants: {
      orientation: {
        horizontal:
          "[&>*:not(:first-child)]:rounded-l-none [&>*:not(:first-child)]:border-l-0 [&>*:not(:last-child)]:rounded-r-none",
        vertical: `flex-col [&>*:not(:first-child)]:rounded-t-none [&>*:not(:first-child)]:border-t-0
           [&>*:not(:last-child)]:rounded-b-none`,
      },
    },
    defaultVariants: {
      orientation: "horizontal",
    },
  },
);

function ButtonGroup({
  className,
  orientation,
  ...props
}: React.ComponentProps<"div"> & VariantProps<typeof buttonGroupVariants>) {
  return (
    <div
      role="group"
      data-slot="button-group"
      data-orientation={orientation}
      className={cn(buttonGroupVariants({ orientation }), className)}
      {...props}
    />
  );
}

function ButtonGroupText({ className, render, ...props }: useRender.ComponentProps<"div">) {
  return useRender({
    defaultTagName: "div",
    props: mergeProps<"div">(
      {
        className: cn(
          `flex items-center gap-1.5 rounded-full bg-field px-3 text-[13px] font-medium whitespace-nowrap text-ink-2 shadow-btn
           [&_svg]:pointer-events-none [&_svg:not([class*='size-'])]:size-3.5`,
          className,
        ),
      },
      props,
    ),
    render,
    state: {
      slot: "button-group-text",
    },
  });
}

function ButtonGroupSeparator({
  className,
  orientation = "vertical",
  ...props
}: React.ComponentProps<typeof Separator>) {
  return (
    <Separator
      data-slot="button-group-separator"
      orientation={orientation}
      className={cn(
        "relative z-[1] m-0! shrink-0 self-stretch bg-line-strong",
        "data-[orientation=horizontal]:h-px data-[orientation=horizontal]:w-auto",
        "data-[orientation=vertical]:h-auto data-[orientation=vertical]:w-px",
        className,
      )}
      {...props}
    />
  );
}

export { ButtonGroup, ButtonGroupSeparator, ButtonGroupText, buttonGroupVariants };
