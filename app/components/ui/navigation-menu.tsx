"use client";

import * as React from "react";
import { NavigationMenu as NavigationMenuPrimitive } from "@base-ui/react/navigation-menu";
import { cva } from "class-variance-authority";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

/* NavigationMenu — shadcn's Base UI parts and props (including `align` and
 * NavigationMenuPositioner). Triggers are 32px pills; panels open in a
 * window-radius popup anchored under the whole menu (not the hovered trigger),
 * which glides between panel sizes while the content slides in from the
 * direction you moved. */

function NavigationMenu({
  align = "start",
  className,
  children,
  ...props
}: NavigationMenuPrimitive.Root.Props & Pick<NavigationMenuPrimitive.Positioner.Props, "align">) {
  // anchor the popup to the menu itself so it stays put and only resizes between panels
  const [root, setRoot] = React.useState<HTMLElement | null>(null);
  return (
    <NavigationMenuPrimitive.Root
      ref={setRoot}
      data-slot="navigation-menu"
      className={cn("group/navigation-menu relative flex max-w-max flex-1 items-center justify-center", className)}
      {...props}
    >
      {children}
      <NavigationMenuPositioner align={align} anchor={root} />
    </NavigationMenuPrimitive.Root>
  );
}

function NavigationMenuList({ className, ...props }: React.ComponentPropsWithRef<typeof NavigationMenuPrimitive.List>) {
  return (
    <NavigationMenuPrimitive.List
      data-slot="navigation-menu-list"
      className={cn("group flex flex-1 list-none items-center justify-center gap-0.5", className)}
      {...props}
    />
  );
}

function NavigationMenuItem({ className, ...props }: React.ComponentPropsWithRef<typeof NavigationMenuPrimitive.Item>) {
  return <NavigationMenuPrimitive.Item data-slot="navigation-menu-item" className={cn("relative", className)} {...props} />;
}

const navigationMenuTriggerStyle = cva(
  `group/navigation-menu-trigger inline-flex h-8 w-max items-center justify-center gap-1 rounded-full px-3 text-[13px] font-medium
   text-ink-2 outline-none select-none transition-[background-color,color,box-shadow,transform] duration-150 ease-out
   hover:bg-hover hover:text-ink active:scale-[0.97] disabled:pointer-events-none disabled:opacity-50
   focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
   data-popup-open:bg-hover data-popup-open:text-ink data-active:text-ink
   [&_svg]:pointer-events-none [&_svg]:shrink-0`,
);

function NavigationMenuTrigger({ className, children, ...props }: NavigationMenuPrimitive.Trigger.Props) {
  return (
    <NavigationMenuPrimitive.Trigger
      data-slot="navigation-menu-trigger"
      className={cn(navigationMenuTriggerStyle(), "group", className)}
      {...props}
    >
      {children}{" "}
      <HugeiconsIcon
        icon={ArrowDown01Icon}
        size={12}
        strokeWidth={2.25}
        aria-hidden="true"
        className="relative top-px -mr-0.5 text-ink-3 transition-transform duration-200 ease-out-strong group-data-popup-open/navigation-menu-trigger:rotate-180 group-data-popup-open/navigation-menu-trigger:text-ink"
      />
    </NavigationMenuPrimitive.Trigger>
  );
}

function NavigationMenuContent({ className, ...props }: NavigationMenuPrimitive.Content.Props) {
  return (
    <NavigationMenuPrimitive.Content
      data-slot="navigation-menu-content"
      className={cn(
        "h-full w-auto p-1.5",
        // directional slide between panels
        `transition-[opacity,translate] duration-250 ease-out-strong
         data-starting-style:opacity-0 data-ending-style:opacity-0
         data-starting-style:data-[activation-direction=left]:-translate-x-16
         data-starting-style:data-[activation-direction=right]:translate-x-16
         data-ending-style:data-[activation-direction=left]:translate-x-16
         data-ending-style:data-[activation-direction=right]:-translate-x-16`,
        "**:data-[slot=navigation-menu-link]:focus:outline-none",
        className,
      )}
      {...props}
    />
  );
}

function NavigationMenuPositioner({
  className,
  side = "bottom",
  sideOffset = 8,
  align = "start",
  alignOffset = 0,
  ...props
}: NavigationMenuPrimitive.Positioner.Props) {
  return (
    <NavigationMenuPrimitive.Portal>
      <NavigationMenuPrimitive.Positioner
        data-slot="navigation-menu-positioner"
        side={side}
        sideOffset={sideOffset}
        align={align}
        alignOffset={alignOffset}
        className={cn(
          `isolate z-50 h-(--positioner-height) w-(--positioner-width) max-w-(--available-width)
           transition-[top,left,right,bottom] duration-300 ease-out-strong data-instant:transition-none`,
          // hover bridge across the sideOffset gap so the pointer can travel into the panel
          `before:absolute before:content-[''] data-[side=bottom]:before:inset-x-0 data-[side=bottom]:before:-top-2.5
           data-[side=bottom]:before:h-2.5 data-[side=top]:before:inset-x-0 data-[side=top]:before:-bottom-2.5
           data-[side=top]:before:h-2.5`,
          className,
        )}
        {...props}
      >
        <NavigationMenuPrimitive.Popup
          data-slot="navigation-menu-popup"
          className={cn(
            `relative h-(--popup-height) w-(--popup-width) origin-(--transform-origin) rounded-window bg-surface
             text-ink shadow-overlay outline-none`,
            // the popup glides between panel sizes; enter pops in, exit is a touch faster
            `transition-[opacity,scale,width,height] ease-out-strong [transition-duration:200ms,200ms,300ms,300ms]
             data-starting-style:scale-95 data-starting-style:opacity-0
             data-ending-style:scale-95 data-ending-style:opacity-0 data-ending-style:duration-150`,
          )}
        >
          <NavigationMenuPrimitive.Viewport
            data-slot="navigation-menu-viewport"
            className="relative size-full overflow-hidden rounded-window"
          />
        </NavigationMenuPrimitive.Popup>
      </NavigationMenuPrimitive.Positioner>
    </NavigationMenuPrimitive.Portal>
  );
}

function NavigationMenuLink({ className, ...props }: NavigationMenuPrimitive.Link.Props) {
  return (
    <NavigationMenuPrimitive.Link
      data-slot="navigation-menu-link"
      className={cn(
        `flex flex-col gap-0.5 rounded-control p-2 text-[13px] text-ink outline-none transition-colors duration-150
         hover:bg-hover focus:bg-hover focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         data-active:bg-hover
         [&_svg:not([class*='size-'])]:size-4 [&_svg:not([class*='text-'])]:text-ink-3`,
        className,
      )}
      {...props}
    />
  );
}

/* Base UI has no free-floating indicator; like shadcn's base-nova this is built
 * on NavigationMenu.Icon (it reflects `data-popup-open` from its item). */
function NavigationMenuIndicator({
  className,
  ...props
}: React.ComponentPropsWithRef<typeof NavigationMenuPrimitive.Icon>) {
  return (
    <NavigationMenuPrimitive.Icon
      data-slot="navigation-menu-indicator"
      className={cn(
        `top-full z-1 flex h-2 items-end justify-center overflow-hidden opacity-0 transition-opacity duration-150
         data-popup-open:opacity-100`,
        className,
      )}
      {...props}
    >
      <div className="relative top-[60%] size-2 rotate-45 rounded-tl-[2px] bg-surface shadow-hairline" />
    </NavigationMenuPrimitive.Icon>
  );
}

export {
  NavigationMenu,
  NavigationMenuContent,
  NavigationMenuIndicator,
  NavigationMenuItem,
  NavigationMenuLink,
  NavigationMenuList,
  NavigationMenuTrigger,
  navigationMenuTriggerStyle,
  NavigationMenuPositioner,
};
