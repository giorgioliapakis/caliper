"use client";

import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { Toggle as TogglePrimitive } from "@base-ui/react/toggle";
import { ToggleGroup as ToggleGroupPrimitive } from "@base-ui/react/toggle-group";

import { cn } from "@/lib/utils";
import { toggleVariants } from "@/components/ui/toggle";

/* ─────────────────────────────────────────────────────────
 * TOGGLE GROUP — a segmented control
 *
 * spacing={0} (default) sits the items on a pill track; spacing > 0 lays them
 * out as loose chips like FilterTable's filters. With type="single" the
 * pressed item's pill is ONE shared layer that glides between items
 * (220ms ease-out-strong), the same idea as GlideMenu. With `multiple` each
 * pressed item paints on its own. Built on Base UI: `value` is always an
 * array (`defaultValue={["week"]}`), pressed items carry `data-pressed`.
 * ───────────────────────────────────────────────────────── */

type ToggleGroupContextValue = VariantProps<typeof toggleVariants> & {
  spacing?: number;
  orientation?: "horizontal" | "vertical";
  glide?: boolean;
};

const ToggleGroupContext = React.createContext<ToggleGroupContextValue>({
  size: "default",
  variant: "default",
  spacing: 0,
  orientation: "horizontal",
  glide: false,
});

const toggleGroupItemVariants = cva(
  `relative z-[1] inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full font-medium whitespace-nowrap
   text-ink-2 outline-none select-none transition-[background-color,box-shadow,color,transform] duration-150 ease-out
   hover:text-ink focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
   disabled:pointer-events-none disabled:opacity-50 data-disabled:pointer-events-none data-disabled:opacity-50
   [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5`,
  {
    variants: {
      size: {
        sm: "h-[22px] min-w-[22px] px-2 text-[12px] [&_svg:not([class*='size-'])]:size-3",
        default: "h-[26px] min-w-[26px] px-2.5 text-[12.5px]",
        lg: "h-[30px] min-w-[30px] px-3 text-[13px]",
      },
    },
    defaultVariants: { size: "default" },
  },
);

type Box = { x: number; y: number; w: number; h: number; visible: boolean; instant: boolean };

function ToggleGroup({
  className,
  variant,
  size,
  spacing = 0,
  orientation = "horizontal",
  multiple = false,
  children,
  ref,
  style,
  ...props
}: ToggleGroupPrimitive.Props &
  VariantProps<typeof toggleVariants> & {
    spacing?: number;
    orientation?: "horizontal" | "vertical";
  }) {
  const rootRef = React.useRef<HTMLDivElement | null>(null);
  const [box, setBox] = React.useState<Box | null>(null);
  const outline = variant === "outline";
  const track = spacing === 0;
  /* outline chips carry their own surface, so there is nothing to glide over */
  const glide = !multiple && !(outline && !track);

  const setRefs = React.useCallback(
    (node: HTMLDivElement | null) => {
      rootRef.current = node;
      if (typeof ref === "function") ref(node);
      else if (ref) ref.current = node;
    },
    [ref],
  );

  React.useLayoutEffect(() => {
    const root = rootRef.current;
    if (!glide || !root) return;
    let last: Omit<Box, "visible" | "instant"> | null = null;
    let shown = false;
    const measure = () => {
      const on = root.querySelector<HTMLElement>('[data-slot="toggle-group-item"][data-pressed]');
      if (!on) {
        shown = false;
        setBox((b) => (b ? { ...b, visible: false } : null));
        return;
      }
      const next = { x: on.offsetLeft, y: on.offsetTop, w: on.offsetWidth, h: on.offsetHeight };
      /* first placement (or reappearing) snaps into place; later moves glide */
      setBox({ ...next, visible: true, instant: !shown || last === null });
      last = next;
      shown = true;
    };
    measure();
    const mutations = new MutationObserver(measure);
    mutations.observe(root, { subtree: true, attributes: true, attributeFilter: ["data-pressed"] });
    const resize = new ResizeObserver(measure);
    resize.observe(root);
    return () => {
      mutations.disconnect();
      resize.disconnect();
    };
  }, [glide]);

  return (
    <ToggleGroupPrimitive
      ref={setRefs}
      data-slot="toggle-group"
      data-variant={variant}
      data-size={size}
      data-spacing={spacing}
      data-orientation={orientation}
      orientation={orientation}
      multiple={multiple}
      style={(state) =>
        ({ "--gap": spacing, ...(typeof style === "function" ? style(state) : style) }) as React.CSSProperties
      }
      className={cn(
        "group/toggle-group relative isolate flex w-fit items-center gap-[--spacing(var(--gap))]",
        orientation === "vertical" && "flex-col items-stretch",
        track && "rounded-full p-[3px]",
        track && (outline ? "bg-surface shadow-btn" : "bg-field shadow-[inset_0_0_0_1px_var(--line)]"),
        // style-ok: a vertical track is a stack of pills; 16 keeps the ends round
        orientation === "vertical" && track && "rounded-[16px]",
        // invalid (e.g. via FormControl): the same red halo fields use
        "transition-shadow duration-150 aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]",
        className,
      )}
      {...props}
    >
      {glide && (
        <span
          aria-hidden
          data-slot="toggle-group-indicator"
          className={cn(
            "pointer-events-none absolute top-0 left-0 z-0 rounded-full",
            outline ? "bg-ink" : "bg-surface shadow-btn",
            !outline && track && "dark:bg-hover-2",
          )}
          style={{
            width: box?.w ?? 0,
            height: box?.h ?? 0,
            transform: `translate(${box?.x ?? 0}px, ${box?.y ?? 0}px)`,
            opacity: box?.visible ? 1 : 0,
            transition: box?.instant
              ? "opacity 150ms ease"
              : "transform 220ms var(--ease-out-strong), width 220ms var(--ease-out-strong), height 220ms var(--ease-out-strong), opacity 150ms ease",
          }}
        />
      )}
      <ToggleGroupContext.Provider value={{ variant, size, spacing, orientation, glide }}>{children}</ToggleGroupContext.Provider>
    </ToggleGroupPrimitive>
  );
}

function ToggleGroupItem({
  className,
  children,
  variant,
  size,
  ...props
}: TogglePrimitive.Props & VariantProps<typeof toggleVariants>) {
  const context = React.useContext(ToggleGroupContext);
  const resolvedVariant = context.variant || variant;
  const resolvedSize = context.size || size;
  const outline = resolvedVariant === "outline";
  const track = (context.spacing ?? 0) === 0;

  return (
    <TogglePrimitive
      data-slot="toggle-group-item"
      data-variant={resolvedVariant}
      data-size={resolvedSize}
      data-spacing={context.spacing}
      className={cn(
        toggleGroupItemVariants({ size: resolvedSize }),
        /* loose chips get FilterTable's hover wash */
        !track && !outline && "hover:bg-hover",
        !track && outline && "bg-surface shadow-btn hover:bg-inset",
        context.glide
          ? /* the shared indicator paints the pressed state */
            outline
            ? "data-pressed:text-canvas data-pressed:hover:text-canvas"
            : "data-pressed:text-ink data-pressed:hover:bg-transparent"
          : cn(
              "active:scale-[0.96]",
              outline
                ? "data-pressed:bg-ink data-pressed:text-canvas data-pressed:hover:bg-ink"
                : "data-pressed:bg-surface data-pressed:text-ink data-pressed:shadow-btn",
              !outline && track && "dark:data-pressed:bg-hover-2",
            ),
        className,
      )}
      {...props}
    >
      {children}
    </TogglePrimitive>
  );
}

export { ToggleGroup, ToggleGroupItem };
