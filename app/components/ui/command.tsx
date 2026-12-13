"use client";

import * as React from "react";
import { Command as CommandPrimitive } from "cmdk";
import { HugeiconsIcon } from "@hugeicons/react";
import { Search01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";

/* ─────────────────────────────────────────────────────────
 * Gliding highlight — one layer inside the list glides to whichever item
 * cmdk marks `data-selected`, so arrow keys, pointer and filtering all move
 * the same highlight. Items keep a plain bg-hover fallback that the list
 * suppresses while the layer is in charge.
 * ───────────────────────────────────────────────────────── */

const GLIDE_TRANSITION =
  "transform 220ms cubic-bezier(0.23,1,0.32,1), width 220ms cubic-bezier(0.23,1,0.32,1), height 220ms cubic-bezier(0.23,1,0.32,1), opacity 150ms ease";

function assignRef<T>(ref: React.Ref<T> | undefined, value: T | null) {
  if (typeof ref === "function") ref(value);
  else if (ref) (ref as React.RefObject<T | null>).current = value;
}

function useGlide(forwardedRef: React.Ref<HTMLDivElement> | undefined) {
  return React.useCallback(
    (node: HTMLDivElement | null) => {
      assignRef(forwardedRef, node);
      if (!node) return;
      const layer = node.querySelector<HTMLElement>("[data-glide-layer]");
      if (!layer) return;

      let shown = false;

      const place = () => {
        const row = node.querySelector<HTMLElement>('[cmdk-item][data-selected="true"]');
        if (!row) {
          shown = false;
          layer.style.opacity = "0";
          return;
        }
        let top = 0;
        let left = 0;
        let el: HTMLElement | null = row;
        while (el && el !== node) {
          top += el.offsetTop;
          left += el.offsetLeft;
          el = el.offsetParent as HTMLElement | null;
        }
        const style = layer.style;
        if (!shown) style.transition = "none";
        style.transform = `translate(${left}px, ${top}px)`;
        style.width = `${row.offsetWidth}px`;
        style.height = `${row.offsetHeight}px`;
        if (!shown) {
          void layer.offsetWidth; // commit the snap before re-enabling the glide
          style.transition = GLIDE_TRANSITION;
        }
        style.opacity = "1";
        shown = true;
      };

      place();
      const observer = new MutationObserver(place);
      observer.observe(node, {
        subtree: true,
        childList: true,
        attributes: true,
        attributeFilter: ["data-selected", "hidden"],
      });
      return () => observer.disconnect();
    },
    [forwardedRef],
  );
}

function Command({ className, ...props }: React.ComponentProps<typeof CommandPrimitive>) {
  return (
    <CommandPrimitive
      data-slot="command"
      className={cn("flex h-full w-full flex-col overflow-hidden rounded-card bg-surface text-ink", className)}
      {...props}
    />
  );
}

const paletteClass =
  "rounded-window **:data-[slot=command-input-wrapper]:h-12 **:data-[slot=command-input-wrapper]:pr-12 **:data-[slot=command-list]:max-h-[min(360px,60vh)] [&_[cmdk-group]]:px-1.5 [&_[cmdk-group]:not([hidden])_~[cmdk-group]]:pt-0 [&_[cmdk-input]]:h-12 [&_[cmdk-input]]:text-[14px]";

/* Children can be the palette parts (we wrap them in <Command>) or, as in
 * shadcn's Base UI version, your own <Command> — which then gets the palette look. */
function CommandDialog({
  title = "Command Palette",
  description = "Search for a command to run...",
  children,
  className,
  showCloseButton = true,
  ...props
}: Omit<React.ComponentProps<typeof Dialog>, "children"> & {
  title?: string;
  description?: string;
  className?: string;
  showCloseButton?: boolean;
  children: React.ReactNode;
}) {
  const ownCommand = React.isValidElement<React.ComponentProps<typeof Command>>(children) && children.type === Command;
  return (
    <Dialog {...props}>
      {/* pinned near the top so the palette grows downward as results change */}
      <DialogContent
        className={cn(
          "top-[18vh] translate-y-0 gap-0 overflow-hidden p-0 data-starting-style:translate-y-1 sm:max-w-[34rem]",
          className,
        )}
        showCloseButton={showCloseButton}
      >
        <DialogHeader className="sr-only">
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        {ownCommand ? (
          React.cloneElement(children, { className: cn(paletteClass, children.props.className) })
        ) : (
          <Command className={paletteClass}>{children}</Command>
        )}
      </DialogContent>
    </Dialog>
  );
}

function CommandInput({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Input>) {
  return (
    <div data-slot="command-input-wrapper" className="flex h-10 items-center gap-2 border-b border-line px-3">
      <HugeiconsIcon icon={Search01Icon} size={15} strokeWidth={2} className="shrink-0 text-ink-3" />
      <CommandPrimitive.Input
        data-slot="command-input"
        className={cn(
          "flex h-10 w-full bg-transparent text-[13px] text-ink outline-none placeholder:text-ink-3 disabled:cursor-not-allowed disabled:opacity-50",
          className,
        )}
        {...props}
      />
    </div>
  );
}

/* the list eases to its new height as results filter in and out */
function CommandList({ className, ref, children, ...props }: React.ComponentProps<typeof CommandPrimitive.List>) {
  const glideRef = useGlide(ref);
  return (
    <CommandPrimitive.List
      ref={glideRef}
      data-slot="command-list"
      className={cn(
        "relative h-(--cmdk-list-height) max-h-[300px] scroll-py-1 overflow-x-hidden overflow-y-auto overscroll-contain transition-[height] duration-200 ease-out-strong",
        "**:data-[selected=true]:bg-transparent!",
        className,
      )}
      {...props}
    >
      <span
        aria-hidden
        data-glide-layer
        className="pointer-events-none absolute top-0 left-0 rounded-chip bg-hover opacity-0"
      />
      {children}
    </CommandPrimitive.List>
  );
}

function CommandEmpty({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Empty>) {
  return (
    <CommandPrimitive.Empty
      data-slot="command-empty"
      className={cn("py-8 text-center text-[13px] text-ink-3", className)}
      {...props}
    />
  );
}

function CommandGroup({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Group>) {
  return (
    <CommandPrimitive.Group
      data-slot="command-group"
      className={cn(
        "overflow-hidden p-1 text-ink [&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:pt-1.5 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-[11px] [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:text-ink-3",
        className,
      )}
      {...props}
    />
  );
}

function CommandSeparator({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Separator>) {
  return (
    <CommandPrimitive.Separator
      data-slot="command-separator"
      className={cn("-mx-1 h-px bg-line", className)}
      {...props}
    />
  );
}

function CommandItem({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Item>) {
  return (
    <CommandPrimitive.Item
      data-slot="command-item"
      className={cn(
        "relative flex h-8 cursor-default items-center gap-2 rounded-chip px-2 text-[13px] text-ink outline-none select-none",
        "data-[disabled=true]:pointer-events-none data-[disabled=true]:opacity-50 data-[selected=true]:bg-hover",
        "[&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4 [&_svg:not([class*='text-'])]:text-ink-2",
        className,
      )}
      {...props}
    />
  );
}

function CommandShortcut({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      data-slot="command-shortcut"
      className={cn("ml-auto pl-4 text-[11px] tracking-wide text-ink-3", className)}
      {...props}
    />
  );
}

export {
  Command,
  CommandDialog,
  CommandInput,
  CommandList,
  CommandEmpty,
  CommandGroup,
  CommandItem,
  CommandShortcut,
  CommandSeparator,
};
