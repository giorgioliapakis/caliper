import * as React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

/* The browser's own <select>, dressed as a Giorgio field. Use it where a
 * native picker is the better UX (mobile, long lists, forms without JS).
 * As in shadcn's Base UI style, `className` lands on the wrapper; the
 * select fills it. */
function NativeSelect({
  className,
  size = "default",
  ...props
}: Omit<React.ComponentProps<"select">, "size"> & { size?: "sm" | "default" }) {
  return (
    <div
      className={cn("group/native-select relative w-fit has-[select:disabled]:opacity-50", className)}
      data-slot="native-select-wrapper"
      data-size={size}
    >
      <select
        data-slot="native-select"
        data-size={size}
        className={cn(
          `h-8 w-full min-w-0 appearance-none rounded-control bg-surface py-0 pr-8 pl-2.5 text-[13px] text-ink shadow-btn outline-none
           transition-[box-shadow,background-color] duration-150 ease-out hover:bg-inset dark:scheme-dark
           disabled:pointer-events-none disabled:cursor-not-allowed
           data-[size=sm]:h-7 data-[size=sm]:text-[12.5px]`,
          "focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
          "aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]",
        )}
        {...props}
      />
      <HugeiconsIcon
        icon={ArrowDown01Icon}
        size={14}
        strokeWidth={2}
        className="pointer-events-none absolute top-1/2 right-2 size-3.5 -translate-y-1/2 text-ink-3 select-none"
        aria-hidden="true"
        data-slot="native-select-icon"
      />
    </div>
  );
}

function NativeSelectOption({ className, ...props }: React.ComponentProps<"option">) {
  return <option data-slot="native-select-option" className={cn("bg-[Canvas] text-[CanvasText]", className)} {...props} />;
}

function NativeSelectOptGroup({ className, ...props }: React.ComponentProps<"optgroup">) {
  return (
    <optgroup data-slot="native-select-optgroup" className={cn("bg-[Canvas] text-[CanvasText]", className)} {...props} />
  );
}

export { NativeSelect, NativeSelectOptGroup, NativeSelectOption };
