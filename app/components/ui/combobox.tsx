"use client";

import * as React from "react";
import { Combobox as ComboboxPrimitive } from "@base-ui/react/combobox";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon, Cancel01Icon, Search01Icon, Tick02Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { glideContainerClass, glideLayerClass, useMenuGlide } from "@/hooks/use-menu-glide";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";

/* A filterable Select. Pass `items` to the Root so filtering, the empty state
 * and `ComboboxValue` all work from data; `multiple` switches to chips. */
const Combobox = ComboboxPrimitive.Root;

function ComboboxValue({ ...props }: ComboboxPrimitive.Value.Props) {
  return <ComboboxPrimitive.Value data-slot="combobox-value" {...props} />;
}

function ComboboxTrigger({ className, children, ...props }: ComboboxPrimitive.Trigger.Props) {
  return (
    <ComboboxPrimitive.Trigger
      data-slot="combobox-trigger"
      className={cn("[&_svg:not([class*='size-'])]:size-3.5", className)}
      {...props}
    >
      {children}
      <HugeiconsIcon
        icon={ArrowDown01Icon}
        size={14}
        strokeWidth={2}
        className="pointer-events-none size-3.5 text-ink-3 transition-transform duration-200 ease-out-strong in-data-popup-open:rotate-180"
      />
    </ComboboxPrimitive.Trigger>
  );
}

function ComboboxClear({ className, ...props }: ComboboxPrimitive.Clear.Props) {
  return (
    <ComboboxPrimitive.Clear
      data-slot="combobox-clear"
      aria-label="Clear"
      render={<InputGroupButton variant="quiet" size="icon-xs" />}
      className={cn(
        "text-ink-3 hover:text-ink data-starting-style:scale-75 data-starting-style:opacity-0 transition-[opacity,scale,color,background-color] duration-150 ease-out-strong",
        className,
      )}
      {...props}
    >
      <HugeiconsIcon icon={Cancel01Icon} size={12} strokeWidth={2} className="pointer-events-none size-3" />
    </ComboboxPrimitive.Clear>
  );
}

/* The field: our InputGroup chrome (surface, hairline, brand focus halo) with
 * a bare input inside. The group is Base UI's InputGroup, so the popup anchors
 * to (and matches the width of) the whole field, not just the text box. */
function ComboboxInput({
  className,
  children,
  disabled = false,
  showTrigger = true,
  showClear = false,
  ...props
}: ComboboxPrimitive.Input.Props & {
  showTrigger?: boolean;
  showClear?: boolean;
}) {
  return (
    <ComboboxPrimitive.InputGroup
      render={
        <InputGroup
          data-slot="input-group"
          className={cn(
            `w-auto data-popup-open:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
             has-[[data-slot][aria-invalid=true]]:data-popup-open:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]`,
            className,
          )}
        />
      }
    >
      {/* disabled inputs match :read-only (Input tints those) and the group already fades */}
      <ComboboxPrimitive.Input
        render={
          <InputGroupInput disabled={disabled} className="read-only:bg-transparent disabled:opacity-100" />
        }
        {...props}
      />
      <InputGroupAddon align="inline-end" className="gap-0.5">
        {showTrigger && (
          <InputGroupButton
            size="icon-xs"
            variant="quiet"
            render={<ComboboxTrigger />}
            data-slot="input-group-button"
            aria-label="Open"
            className="group-has-data-[slot=combobox-clear]/input-group:hidden data-pressed:bg-transparent"
            disabled={disabled}
          />
        )}
        {showClear && <ComboboxClear disabled={disabled} />}
      </InputGroupAddon>
      {children}
    </ComboboxPrimitive.InputGroup>
  );
}

function ComboboxContent({
  className,
  side = "bottom",
  sideOffset = 6,
  align = "start",
  alignOffset = 0,
  anchor,
  ...props
}: ComboboxPrimitive.Popup.Props &
  Pick<ComboboxPrimitive.Positioner.Props, "side" | "align" | "sideOffset" | "alignOffset" | "anchor">) {
  return (
    <ComboboxPrimitive.Portal>
      <ComboboxPrimitive.Positioner
        side={side}
        sideOffset={sideOffset}
        align={align}
        alignOffset={alignOffset}
        anchor={anchor}
        className="isolate z-50 outline-none"
      >
        <ComboboxPrimitive.Popup
          data-slot="combobox-content"
          data-chips={!!anchor}
          className={cn(
            `group/combobox-content relative flex max-h-(--available-height) w-(--anchor-width) max-w-(--available-width)
             min-w-[max(10rem,var(--anchor-width))] origin-(--transform-origin) flex-col overflow-hidden rounded-card
             bg-surface text-ink shadow-raised outline-none
             data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-open:duration-180 data-open:ease-out-strong
             data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95 data-closed:duration-120
             data-[side=bottom]:slide-in-from-top-1 data-[side=inline-end]:slide-in-from-left-1
             data-[side=inline-start]:slide-in-from-right-1 data-[side=left]:slide-in-from-right-1
             data-[side=right]:slide-in-from-left-1 data-[side=top]:slide-in-from-bottom-1
             *:data-[slot=input-group]:m-1 *:data-[slot=input-group]:mb-0 *:data-[slot=input-group]:h-8
             *:data-[slot=input-group]:bg-inset *:data-[slot=input-group]:shadow-hairline!`,
            className,
          )}
          {...props}
        />
      </ComboboxPrimitive.Positioner>
    </ComboboxPrimitive.Portal>
  );
}

const findHighlightedItem = (root: HTMLElement) =>
  root.querySelector<HTMLElement>("[data-slot=combobox-item][data-highlighted]");

/* One highlight layer glides to whichever item Base UI marks
 * `data-highlighted`: pointer, arrow keys and filtering all move it. */
function ComboboxList({ className, children, ref, ...props }: ComboboxPrimitive.List.Props) {
  const glideRef = useMenuGlide(ref, findHighlightedItem);
  return (
    <ComboboxPrimitive.List
      ref={glideRef}
      data-slot="combobox-list"
      className={cn(
        glideContainerClass,
        `no-scrollbar max-h-[min(18rem,calc(var(--available-height)-2.25rem))] scroll-py-1 overflow-y-auto
         overscroll-contain p-1 data-empty:p-0`,
        className,
      )}
      {...props}
    >
      {/* rows are always full-width, so the layer spans the list instead of
          taking a measured width (the popup can still be sizing up when first measured) */}
      <span aria-hidden data-glide-layer className={cn(glideLayerClass, "w-[calc(100%-0.5rem)]!")} />
      {typeof children === "function" ? (
        <ComboboxPrimitive.Collection>{children}</ComboboxPrimitive.Collection>
      ) : (
        children
      )}
    </ComboboxPrimitive.List>
  );
}

function ComboboxItem({ className, children, ...props }: ComboboxPrimitive.Item.Props) {
  return (
    <ComboboxPrimitive.Item
      data-slot="combobox-item"
      className={cn(
        `relative flex min-h-8 w-full cursor-default items-center gap-2 rounded-chip py-1.5 pr-8 pl-2 text-[13px] text-ink
         outline-hidden select-none data-highlighted:bg-hover
         data-disabled:pointer-events-none data-disabled:opacity-50
         [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5 [&_svg:not([class*='text-'])]:text-ink-2`,
        className,
      )}
      {...props}
    >
      {children}
      <ComboboxPrimitive.ItemIndicator
        render={
          <span
            data-slot="combobox-item-indicator"
            className="pointer-events-none absolute right-2 flex size-3.5 animate-pop-in items-center justify-center"
          />
        }
      >
        <HugeiconsIcon icon={Tick02Icon} size={14} strokeWidth={2} className="text-ink" />
      </ComboboxPrimitive.ItemIndicator>
    </ComboboxPrimitive.Item>
  );
}

function ComboboxGroup({ className, ...props }: ComboboxPrimitive.Group.Props) {
  return <ComboboxPrimitive.Group data-slot="combobox-group" className={cn("scroll-my-1", className)} {...props} />;
}

function ComboboxLabel({ className, ...props }: ComboboxPrimitive.GroupLabel.Props) {
  return (
    <ComboboxPrimitive.GroupLabel
      data-slot="combobox-label"
      className={cn("px-2 pt-1.5 pb-1 text-[11px] font-medium text-ink-3", className)}
      {...props}
    />
  );
}

function ComboboxCollection({ ...props }: ComboboxPrimitive.Collection.Props) {
  return <ComboboxPrimitive.Collection data-slot="combobox-collection" {...props} />;
}

/* Base UI keeps this mounted as a live region and only renders children
 * when nothing matches; we add the search tile from the Search block. */
function ComboboxEmpty({ className, children, ...props }: ComboboxPrimitive.Empty.Props) {
  return (
    <ComboboxPrimitive.Empty
      data-slot="combobox-empty"
      className={cn(
        `hidden w-full flex-col items-center justify-center gap-0.5 px-4 py-6 text-center text-[12px] text-ink-3
         group-data-empty/combobox-content:flex
         [&>:nth-child(2)]:text-[13px] [&>:nth-child(2)]:font-medium [&>:nth-child(2)]:text-ink`,
        className,
      )}
      render={(renderProps) => (
        <div {...renderProps}>
          {renderProps.children != null && (
            <>
              <span
                aria-hidden
                className="mb-2 flex size-8 animate-fade-in items-center justify-center rounded-control bg-inset text-ink-3 shadow-hairline"
              >
                <HugeiconsIcon icon={Search01Icon} size={15} strokeWidth={1.8} />
              </span>
              {typeof renderProps.children === "string" ? <span>{renderProps.children}</span> : renderProps.children}
            </>
          )}
        </div>
      )}
      {...props}
    >
      {children}
    </ComboboxPrimitive.Empty>
  );
}

function ComboboxSeparator({ className, ...props }: ComboboxPrimitive.Separator.Props) {
  return (
    <ComboboxPrimitive.Separator
      data-slot="combobox-separator"
      className={cn("pointer-events-none -mx-1 my-1 h-px bg-line", className)}
      {...props}
    />
  );
}

/* The multi-select field: chips wrap inside the same field chrome. */
function ComboboxChips({
  className,
  ...props
}: React.ComponentPropsWithRef<typeof ComboboxPrimitive.Chips> & ComboboxPrimitive.Chips.Props) {
  return (
    <ComboboxPrimitive.Chips
      data-slot="combobox-chips"
      className={cn(
        `flex min-h-8 cursor-text flex-wrap items-center gap-1 rounded-control bg-surface px-2.5 py-[5px] text-[13px]
         text-ink shadow-btn transition-[box-shadow,background-color] duration-150 ease-out
         has-data-[slot=combobox-chip]:pl-[5px]
         focus-within:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         has-aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]
         has-disabled:cursor-not-allowed has-disabled:opacity-50`,
        className,
      )}
      onMouseDown={(event) => {
        /* clicking the field's empty space focuses the text box */
        if (event.target === event.currentTarget) {
          event.preventDefault();
          event.currentTarget.querySelector<HTMLInputElement>("[data-slot=combobox-chip-input]")?.focus();
        }
      }}
      {...props}
    />
  );
}

/* A small neutral pill (color is a condiment). The remove X fades in over the
 * pill's tail on hover or keyboard highlight, so chips never shift; on touch
 * it's always shown. */
function ComboboxChip({
  className,
  children,
  showRemove = true,
  ...props
}: ComboboxPrimitive.Chip.Props & {
  showRemove?: boolean;
}) {
  return (
    <ComboboxPrimitive.Chip
      data-slot="combobox-chip"
      className={cn(
        `group/chip relative flex h-[22px] w-fit animate-pop-in cursor-default items-center gap-1 overflow-hidden rounded-full
         bg-field px-2 text-[12px] leading-none font-medium whitespace-nowrap text-ink shadow-hairline outline-none
         transition-shadow duration-150
         data-highlighted:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         has-disabled:pointer-events-none has-disabled:cursor-not-allowed has-disabled:opacity-50
         [@media(hover:none)]:has-data-[slot=combobox-chip-remove]:pr-0.5
         [&_svg:not([class*='size-'])]:size-3`,
        className,
      )}
      {...props}
    >
      {children}
      {showRemove && (
        <ComboboxPrimitive.ChipRemove
          data-slot="combobox-chip-remove"
          aria-label="Remove"
          className={`absolute inset-y-0 right-0 flex items-center pr-[3px] pl-3 text-ink-2 opacity-0
            bg-[linear-gradient(to_right,transparent,var(--field)_45%)] transition-opacity duration-150 ease-out
            group-hover/chip:opacity-100 group-data-highlighted/chip:opacity-100 focus-visible:opacity-100
            [@media(hover:none)]:static [@media(hover:none)]:bg-none [@media(hover:none)]:p-0 [@media(hover:none)]:opacity-100`}
        >
          <span className="flex size-4 items-center justify-center rounded-full transition-colors duration-100 hover:bg-hover-2 hover:text-ink">
            <HugeiconsIcon icon={Cancel01Icon} size={10} strokeWidth={2.4} className="pointer-events-none size-2.5" />
          </span>
        </ComboboxPrimitive.ChipRemove>
      )}
    </ComboboxPrimitive.Chip>
  );
}

function ComboboxChipsInput({ className, ...props }: ComboboxPrimitive.Input.Props) {
  return (
    <ComboboxPrimitive.Input
      data-slot="combobox-chip-input"
      className={cn(
        "h-[22px] min-w-16 flex-1 bg-transparent px-1 text-[13px] text-ink outline-none placeholder:text-ink-3 disabled:cursor-not-allowed",
        className,
      )}
      {...props}
    />
  );
}

function useComboboxAnchor() {
  return React.useRef<HTMLDivElement | null>(null);
}

export {
  Combobox,
  ComboboxInput,
  ComboboxContent,
  ComboboxList,
  ComboboxItem,
  ComboboxGroup,
  ComboboxLabel,
  ComboboxCollection,
  ComboboxEmpty,
  ComboboxSeparator,
  ComboboxChips,
  ComboboxChip,
  ComboboxChipsInput,
  ComboboxTrigger,
  ComboboxValue,
  ComboboxClear,
  useComboboxAnchor,
};
