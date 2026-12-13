"use client";

import * as React from "react";
import { Select as SelectPrimitive } from "@base-ui/react/select";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon, ArrowUp01Icon, Tick02Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

/* Base UI's Select.Value renders the raw value unless the Root is given
 * `items` (an array of { value, label } or a value → label map). */
const Select = SelectPrimitive.Root;

function SelectGroup({ className, ...props }: SelectPrimitive.Group.Props) {
  return <SelectPrimitive.Group data-slot="select-group" className={cn("scroll-my-1", className)} {...props} />;
}

function SelectValue({ className, ...props }: SelectPrimitive.Value.Props) {
  return <SelectPrimitive.Value data-slot="select-value" className={cn("flex-1 text-left", className)} {...props} />;
}

function SelectTrigger({
  className,
  size = "default",
  variant = "default",
  children,
  ...props
}: SelectPrimitive.Trigger.Props & {
  size?: "sm" | "default";
  /** `ghost`: no surface until hovered, for toolbars and composers */
  variant?: "default" | "ghost";
}) {
  return (
    <SelectPrimitive.Trigger
      data-slot="select-trigger"
      data-size={size}
      data-variant={variant}
      className={cn(
        `flex w-fit items-center justify-between gap-2 rounded-control bg-surface pr-2 pl-2.5 text-[13px] whitespace-nowrap text-ink
         shadow-btn outline-none select-none transition-[box-shadow,background-color] duration-150 ease-out
         hover:bg-inset data-popup-open:bg-inset
         data-[size=default]:h-8 data-[size=sm]:h-7 data-[size=sm]:text-[12.5px]
         data-placeholder:text-ink-3
         focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]
         disabled:cursor-not-allowed disabled:opacity-50 data-disabled:cursor-not-allowed data-disabled:opacity-50
         *:data-[slot=select-value]:line-clamp-1 *:data-[slot=select-value]:flex *:data-[slot=select-value]:items-center *:data-[slot=select-value]:gap-2
         [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5 [&_svg:not([class*='text-'])]:text-ink-3`,
        variant === "ghost" &&
          "gap-1 bg-transparent px-2 font-medium text-ink-2 shadow-none hover:bg-hover hover:text-ink data-popup-open:bg-hover data-popup-open:text-ink data-[size=sm]:text-[12px]",
        className,
      )}
      {...props}
    >
      {children}
      <SelectPrimitive.Icon data-slot="select-icon" className="flex shrink-0">
        <HugeiconsIcon
          icon={ArrowDown01Icon}
          size={14}
          strokeWidth={2}
          className="size-3.5 text-ink-3 transition-transform duration-200 ease-out-strong in-data-popup-open:rotate-180"
        />
      </SelectPrimitive.Icon>
    </SelectPrimitive.Trigger>
  );
}

const GLIDE_EASE = "cubic-bezier(0.23,1,0.32,1)";

/* One highlight layer that glides to whichever item Base UI marks
 * `data-highlighted`. Pointer hover, arrow keys and typeahead all set that
 * attribute, so watching it keeps every input method in sync. */
function useSelectGlide() {
  return React.useCallback((list: HTMLDivElement | null) => {
    if (!list) return;
    const layer = list.querySelector<HTMLElement>(":scope > [data-slot=select-highlight]");
    if (!layer) return;

    let shown = false;
    let hideTimer = 0;

    const place = () => {
      const item = list.querySelector<HTMLElement>("[data-slot=select-item][data-highlighted]");
      if (!item) {
        /* brief grace so crossing a separator or group label keeps the glide */
        if (shown && !hideTimer) {
          hideTimer = window.setTimeout(() => {
            hideTimer = 0;
            shown = false;
            layer.style.transition = "opacity 150ms ease";
            layer.style.opacity = "0";
          }, 90);
        }
        return;
      }
      window.clearTimeout(hideTimer);
      hideTimer = 0;

      let top = 0;
      let el: HTMLElement | null = item;
      while (el && el !== list) {
        top += el.offsetTop;
        el = el.offsetParent as HTMLElement | null;
      }

      const style = layer.style;
      style.transition = shown
        ? `top 220ms ${GLIDE_EASE}, height 220ms ${GLIDE_EASE}, opacity 150ms ease`
        : "opacity 120ms ease";
      style.top = `${top}px`;
      style.height = `${item.offsetHeight}px`;
      style.opacity = "1";
      shown = true;
    };

    place();
    const observer = new MutationObserver(place);
    observer.observe(list, { subtree: true, childList: true, attributes: true, attributeFilter: ["data-highlighted"] });
    return () => {
      observer.disconnect();
      window.clearTimeout(hideTimer);
    };
  }, []);
}

function SelectContent({
  className,
  children,
  side = "bottom",
  sideOffset = 6,
  align = "center",
  alignOffset = 0,
  alignItemWithTrigger,
  position,
  ...props
}: SelectPrimitive.Popup.Props &
  Pick<SelectPrimitive.Positioner.Props, "align" | "alignOffset" | "side" | "sideOffset" | "alignItemWithTrigger"> & {
    /** Radix-style alias: "popper" = `alignItemWithTrigger={false}`. */
    position?: "item-aligned" | "popper";
  }) {
  const glideRef = useSelectGlide();
  const alignTrigger = alignItemWithTrigger ?? position !== "popper";

  return (
    <SelectPrimitive.Portal>
      <SelectPrimitive.Positioner
        side={side}
        sideOffset={sideOffset}
        align={align}
        alignOffset={alignOffset}
        alignItemWithTrigger={alignTrigger}
        className="isolate z-50 outline-none"
      >
        <SelectPrimitive.Popup
          data-slot="select-content"
          data-align-trigger={alignTrigger}
          className={cn(
            `relative max-h-(--available-height) min-w-[max(8rem,var(--anchor-width))] origin-(--transform-origin)
             data-[side=none]:min-w-[max(8rem,calc(var(--anchor-width)+2px))]
             overflow-x-hidden overflow-y-auto rounded-card bg-surface text-ink shadow-raised outline-none
             data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-open:duration-180 data-open:ease-out-strong
             data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95 data-closed:duration-120
             data-[side=bottom]:slide-in-from-top-1 data-[side=left]:slide-in-from-right-1 data-[side=right]:slide-in-from-left-1 data-[side=top]:slide-in-from-bottom-1`,
            className,
          )}
          {...props}
        >
          <SelectScrollUpButton />
          <SelectPrimitive.List ref={glideRef} className="relative p-1">
            <span
              aria-hidden
              data-slot="select-highlight"
              className="pointer-events-none absolute inset-x-1 top-0 h-0 rounded-chip bg-hover opacity-0"
            />
            {children}
          </SelectPrimitive.List>
          <SelectScrollDownButton />
        </SelectPrimitive.Popup>
      </SelectPrimitive.Positioner>
    </SelectPrimitive.Portal>
  );
}

function SelectLabel({ className, ...props }: SelectPrimitive.GroupLabel.Props) {
  return (
    <SelectPrimitive.GroupLabel
      data-slot="select-label"
      className={cn("px-2 pt-1.5 pb-1 text-[11px] font-medium text-ink-3", className)}
      {...props}
    />
  );
}

function SelectItem({ className, children, ...props }: SelectPrimitive.Item.Props) {
  return (
    <SelectPrimitive.Item
      data-slot="select-item"
      className={cn(
        `relative flex h-8 w-full cursor-default items-center gap-2 rounded-chip pr-8 pl-2 text-[13px] text-ink outline-hidden select-none
         data-disabled:pointer-events-none data-disabled:opacity-50
         [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5 [&_svg:not([class*='text-'])]:text-ink-2
         *:[span]:last:flex *:[span]:last:items-center *:[span]:last:gap-2`,
        className,
      )}
      {...props}
    >
      <SelectPrimitive.ItemIndicator
        render={
          <span
            data-slot="select-item-indicator"
            className="pointer-events-none absolute right-2 flex size-3.5 animate-pop-in items-center justify-center"
          />
        }
      >
        <HugeiconsIcon icon={Tick02Icon} size={14} strokeWidth={2} className="text-ink" />
      </SelectPrimitive.ItemIndicator>
      <SelectPrimitive.ItemText className="whitespace-nowrap">{children}</SelectPrimitive.ItemText>
    </SelectPrimitive.Item>
  );
}

function SelectSeparator({ className, ...props }: SelectPrimitive.Separator.Props) {
  return (
    <SelectPrimitive.Separator
      data-slot="select-separator"
      className={cn("pointer-events-none -mx-1 my-1 h-px bg-line", className)}
      {...props}
    />
  );
}

function SelectScrollUpButton({ className, ...props }: React.ComponentProps<typeof SelectPrimitive.ScrollUpArrow>) {
  return (
    <SelectPrimitive.ScrollUpArrow
      data-slot="select-scroll-up-button"
      className={cn(
        "top-0 z-10 flex h-6 w-full cursor-default items-center justify-center bg-surface text-ink-3",
        className,
      )}
      {...props}
    >
      <HugeiconsIcon icon={ArrowUp01Icon} size={14} strokeWidth={2} />
    </SelectPrimitive.ScrollUpArrow>
  );
}

function SelectScrollDownButton({
  className,
  ...props
}: React.ComponentProps<typeof SelectPrimitive.ScrollDownArrow>) {
  return (
    <SelectPrimitive.ScrollDownArrow
      data-slot="select-scroll-down-button"
      className={cn(
        "bottom-0 z-10 flex h-6 w-full cursor-default items-center justify-center bg-surface text-ink-3",
        className,
      )}
      {...props}
    >
      <HugeiconsIcon icon={ArrowDown01Icon} size={14} strokeWidth={2} />
    </SelectPrimitive.ScrollDownArrow>
  );
}

export {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectScrollDownButton,
  SelectScrollUpButton,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
};
