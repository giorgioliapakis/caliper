"use client";

import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import { cva, type VariantProps } from "class-variance-authority";
import { HugeiconsIcon } from "@hugeicons/react";
import { SidebarLeftIcon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { useIsMobile } from "@/hooks/use-mobile";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";

/* ─────────────────────────────────────────────────────────
 * SIDEBAR — shadcn's composable Sidebar, in Beautiful UI's SidebarNav language.
 *
 *   rail      240px ↔ 52px, 280ms on the link curve. Content is never re-laid
 *             out: rows keep a fixed 10px left inset, so icons stay exactly
 *             where they were while the width closes over the labels.
 *   copy      labels, badges, actions and group labels fade + slide 6px left
 *             (180ms) instead of being removed, so nothing jumps vertically.
 *   hover     one flat bg-hover-2 layer glides between rows (220ms
 *             ease-out-strong); pointer and keyboard focus both drive it.
 *   active    the current row is raised (bg-surface + shadow-btn) and rows sit
 *             gap-1 apart, so the raised pill and the glide never touch.
 *   collapsed icon rows get a right-side Tooltip (`tooltip` prop).
 *   mobile    below 768px the same children render inside our Sheet.
 * ───────────────────────────────────────────────────────── */

const SIDEBAR_COOKIE_NAME = "sidebar_state";
const SIDEBAR_COOKIE_MAX_AGE = 60 * 60 * 24 * 7;
const SIDEBAR_WIDTH = "15rem";
const SIDEBAR_WIDTH_MOBILE = "18rem";
const SIDEBAR_WIDTH_ICON = "3.25rem";
const SIDEBAR_KEYBOARD_SHORTCUT = "b";

/* motion shared by the gap, the container and the fading copy */
const RAIL_MOTION = "duration-280 ease-link";
const COPY_MOTION = "transition-[opacity,translate] duration-180 ease-out";
const COPY_HIDDEN =
  "group-data-[collapsible=icon]:pointer-events-none group-data-[collapsible=icon]:-translate-x-1.5 group-data-[collapsible=icon]:opacity-0";

const FOCUS_RING = "focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]!";

type SidebarContextProps = {
  state: "expanded" | "collapsed";
  open: boolean;
  setOpen: (open: boolean) => void;
  openMobile: boolean;
  setOpenMobile: (open: boolean) => void;
  isMobile: boolean;
  toggleSidebar: () => void;
};

const SidebarContext = React.createContext<SidebarContextProps | null>(null);

function useSidebar() {
  const context = React.useContext(SidebarContext);
  if (!context) {
    throw new Error("useSidebar must be used within a SidebarProvider.");
  }

  return context;
}

function SidebarProvider({
  defaultOpen = true,
  open: openProp,
  onOpenChange: setOpenProp,
  persist = true,
  className,
  style,
  children,
  ...props
}: React.ComponentProps<"div"> & {
  defaultOpen?: boolean;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  /** write the open state to the `sidebar_state` cookie (read it server-side for `defaultOpen`) */
  persist?: boolean;
}) {
  const isMobile = useIsMobile();
  const [openMobile, setOpenMobile] = React.useState(false);

  // Internal state; openProp / setOpenProp control it from outside.
  const [_open, _setOpen] = React.useState(defaultOpen);
  const open = openProp ?? _open;
  const setOpen = React.useCallback(
    (value: boolean | ((value: boolean) => boolean)) => {
      const openState = typeof value === "function" ? value(open) : value;
      if (setOpenProp) {
        setOpenProp(openState);
      } else {
        _setOpen(openState);
      }

      if (persist) {
        document.cookie = `${SIDEBAR_COOKIE_NAME}=${openState}; path=/; max-age=${SIDEBAR_COOKIE_MAX_AGE}`;
      }
    },
    [setOpenProp, open, persist],
  );

  const toggleSidebar = React.useCallback(() => {
    return isMobile ? setOpenMobile((open) => !open) : setOpen((open) => !open);
  }, [isMobile, setOpen, setOpenMobile]);

  // ⌘B / Ctrl+B toggles the sidebar.
  React.useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === SIDEBAR_KEYBOARD_SHORTCUT && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        toggleSidebar();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [toggleSidebar]);

  const state = open ? "expanded" : "collapsed";

  const contextValue = React.useMemo<SidebarContextProps>(
    () => ({ state, open, setOpen, isMobile, openMobile, setOpenMobile, toggleSidebar }),
    [state, open, setOpen, isMobile, openMobile, setOpenMobile, toggleSidebar],
  );

  return (
    <SidebarContext.Provider value={contextValue}>
      <TooltipProvider delay={150}>
        <div
          data-slot="sidebar-wrapper"
          style={
            {
              "--sidebar-width": SIDEBAR_WIDTH,
              "--sidebar-width-icon": SIDEBAR_WIDTH_ICON,
              ...style,
            } as React.CSSProperties
          }
          className={cn("group/sidebar-wrapper flex min-h-svh w-full has-data-[variant=inset]:bg-canvas", className)}
          {...props}
        >
          {children}
        </div>
      </TooltipProvider>
    </SidebarContext.Provider>
  );
}

function Sidebar({
  side = "left",
  variant = "sidebar",
  collapsible = "offcanvas",
  className,
  children,
  dir,
  ...props
}: React.ComponentProps<"div"> & {
  side?: "left" | "right";
  variant?: "sidebar" | "floating" | "inset";
  collapsible?: "offcanvas" | "icon" | "none";
}) {
  const { isMobile, state, openMobile, setOpenMobile } = useSidebar();

  if (collapsible === "none") {
    return (
      <div
        data-slot="sidebar"
        className={cn("flex h-full w-(--sidebar-width) flex-col bg-canvas text-ink", className)}
        {...props}
      >
        {children}
      </div>
    );
  }

  if (isMobile) {
    return (
      <Sheet open={openMobile} onOpenChange={setOpenMobile}>
        <SheetContent
          dir={dir}
          data-sidebar="sidebar"
          data-slot="sidebar"
          data-mobile="true"
          showCloseButton={false}
          className="w-(--sidebar-width) gap-0 bg-canvas p-0 text-ink"
          style={{ "--sidebar-width": SIDEBAR_WIDTH_MOBILE } as React.CSSProperties}
          side={side}
        >
          <SheetHeader className="sr-only">
            <SheetTitle>Sidebar</SheetTitle>
            <SheetDescription>Displays the mobile sidebar.</SheetDescription>
          </SheetHeader>
          <div className="flex h-full w-full flex-col">{children}</div>
        </SheetContent>
      </Sheet>
    );
  }

  return (
    <div
      className="group peer hidden text-ink md:block"
      data-state={state}
      data-collapsible={state === "collapsed" ? collapsible : ""}
      data-variant={variant}
      data-side={side}
      data-slot="sidebar"
    >
      {/* reserves the sidebar's width in the flow on desktop */}
      <div
        data-slot="sidebar-gap"
        className={cn(
          "relative w-(--sidebar-width) bg-transparent transition-[width]",
          RAIL_MOTION,
          "group-data-[collapsible=offcanvas]:w-0",
          "group-data-[side=right]:rotate-180",
          variant === "floating" || variant === "inset"
            ? "group-data-[collapsible=icon]:w-[calc(var(--sidebar-width-icon)+(--spacing(4)))]"
            : "group-data-[collapsible=icon]:w-(--sidebar-width-icon)",
        )}
      />
      <div
        data-slot="sidebar-container"
        data-side={side}
        className={cn(
          "fixed inset-y-0 z-10 hidden h-svh w-(--sidebar-width) transition-[left,right,width] md:flex",
          RAIL_MOTION,
          "data-[side=left]:left-0 data-[side=left]:group-data-[collapsible=offcanvas]:left-[calc(var(--sidebar-width)*-1)]",
          "data-[side=right]:right-0 data-[side=right]:group-data-[collapsible=offcanvas]:right-[calc(var(--sidebar-width)*-1)]",
          variant === "floating" || variant === "inset"
            ? "p-2 group-data-[collapsible=icon]:w-[calc(var(--sidebar-width-icon)+(--spacing(4)))]"
            : "group-data-[collapsible=icon]:w-(--sidebar-width-icon) group-data-[side=left]:border-r group-data-[side=right]:border-l border-line",
          className,
        )}
        {...props}
      >
        <div
          data-sidebar="sidebar"
          data-slot="sidebar-inner"
          className="flex size-full flex-col overflow-hidden bg-canvas group-data-[variant=floating]:rounded-window group-data-[variant=floating]:shadow-card"
        >
          {children}
        </div>
      </div>
    </div>
  );
}

function SidebarTrigger({ className, onClick, ...props }: React.ComponentProps<typeof Button>) {
  const { toggleSidebar } = useSidebar();

  return (
    <Button
      data-sidebar="trigger"
      data-slot="sidebar-trigger"
      variant="quiet"
      size="icon-sm"
      className={cn("text-ink-2 hover:text-ink", className)}
      onClick={(event) => {
        onClick?.(event);
        toggleSidebar();
      }}
      {...props}
    >
      <HugeiconsIcon icon={SidebarLeftIcon} size={16} strokeWidth={1.8} className="rtl:rotate-180" />
      <span className="sr-only">Toggle Sidebar</span>
    </Button>
  );
}

/* a 16px hit strip on the edge: a hairline appears on hover, click toggles */
function SidebarRail({ className, ...props }: React.ComponentProps<"button">) {
  const { toggleSidebar } = useSidebar();

  return (
    <button
      data-sidebar="rail"
      data-slot="sidebar-rail"
      aria-label="Toggle Sidebar"
      tabIndex={-1}
      onClick={toggleSidebar}
      title="Toggle Sidebar"
      className={cn(
        "absolute inset-y-0 z-20 hidden w-4 -translate-x-1/2 outline-none group-data-[side=left]:-right-4 group-data-[side=right]:left-0 sm:flex",
        "after:absolute after:inset-y-3 after:left-1/2 after:w-px after:rounded-full after:transition-colors after:duration-150 hover:after:bg-line-strong",
        "in-data-[side=left]:cursor-w-resize in-data-[side=right]:cursor-e-resize",
        "[[data-side=left][data-state=collapsed]_&]:cursor-e-resize [[data-side=right][data-state=collapsed]_&]:cursor-w-resize",
        "group-data-[collapsible=offcanvas]:translate-x-0 group-data-[collapsible=offcanvas]:after:left-full hover:group-data-[collapsible=offcanvas]:bg-canvas",
        "[[data-side=left][data-collapsible=offcanvas]_&]:-right-2",
        "[[data-side=right][data-collapsible=offcanvas]_&]:-left-2",
        className,
      )}
      {...props}
    />
  );
}

/* The content pane beside the sidebar. A <main> by default; if the pages
 * inside render their own <main>, pass `render={<div />}` to avoid nesting. */
function SidebarInset({ className, render, ...props }: useRender.ComponentProps<"main">) {
  return useRender({
    defaultTagName: "main",
    props: mergeProps<"main">(
      {
        className: cn(
          "relative flex w-full min-w-0 flex-1 flex-col bg-page",
          "md:peer-data-[variant=inset]:m-2 md:peer-data-[variant=inset]:ml-0 md:peer-data-[variant=inset]:rounded-window md:peer-data-[variant=inset]:shadow-card",
          "md:peer-data-[variant=inset]:peer-data-[collapsible=offcanvas]:ml-2",
          className,
        ),
      },
      props,
    ),
    render,
    state: { slot: "sidebar-inset" },
  });
}

function SidebarInput({ className, ...props }: React.ComponentProps<typeof Input>) {
  return (
    <Input
      data-slot="sidebar-input"
      data-sidebar="input"
      className={cn("h-8 w-full bg-field shadow-hairline", COPY_MOTION, COPY_HIDDEN, className)}
      {...props}
    />
  );
}

function SidebarHeader({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div data-slot="sidebar-header" data-sidebar="header" className={cn("flex flex-col gap-2 p-2", className)} {...props} />
  );
}

function SidebarFooter({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div data-slot="sidebar-footer" data-sidebar="footer" className={cn("flex flex-col gap-2 p-2", className)} {...props} />
  );
}

function SidebarSeparator({ className, ...props }: React.ComponentProps<typeof Separator>) {
  return (
    <Separator
      data-slot="sidebar-separator"
      data-sidebar="separator"
      className={cn("mx-2 w-auto bg-line data-[orientation=horizontal]:w-auto", className)}
      {...props}
    />
  );
}

function SidebarContent({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-content"
      data-sidebar="content"
      className={cn(
        "flex min-h-0 flex-1 flex-col gap-0 overflow-auto scrollbar-none group-data-[collapsible=icon]:overflow-hidden",
        className,
      )}
      {...props}
    />
  );
}

function SidebarGroup({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-group"
      data-sidebar="group"
      className={cn("relative flex w-full min-w-0 flex-col p-2", className)}
      {...props}
    />
  );
}

/* fades in place when collapsed (no height change), so the icons below stay put */
function SidebarGroupLabel({
  className,
  render,
  ...props
}: useRender.ComponentProps<"div"> & React.ComponentProps<"div">) {
  return useRender({
    defaultTagName: "div",
    props: mergeProps<"div">(
      {
        className: cn(
          "flex h-7 shrink-0 items-center gap-1.5 overflow-hidden rounded-chip px-2.5 text-[11.5px] font-medium whitespace-nowrap text-ink-3 outline-none",
          COPY_MOTION,
          COPY_HIDDEN,
          FOCUS_RING,
          "[&>svg]:size-3.5 [&>svg]:shrink-0",
          className,
        ),
      },
      props,
    ),
    render,
    state: {
      slot: "sidebar-group-label",
      sidebar: "group-label",
    },
  });
}

function SidebarGroupAction({
  className,
  render,
  ...props
}: useRender.ComponentProps<"button"> & React.ComponentProps<"button">) {
  return useRender({
    defaultTagName: "button",
    props: mergeProps<"button">(
      {
        className: cn(
          "absolute top-3 right-3 flex size-5 items-center justify-center rounded-chip p-0 text-ink-3 outline-none",
          "transition-[opacity,translate,color,background-color,scale] duration-150 hover:bg-hover-2 hover:text-ink active:scale-[0.92]",
          "after:absolute after:-inset-2 md:after:hidden [&>svg]:size-3.5 [&>svg]:shrink-0",
          COPY_HIDDEN,
          FOCUS_RING,
          className,
        ),
      },
      props,
    ),
    render,
    state: {
      slot: "sidebar-group-action",
      sidebar: "group-action",
    },
  });
}

function SidebarGroupContent({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-group-content"
      data-sidebar="group-content"
      className={cn("w-full text-[13px]", className)}
      {...props}
    />
  );
}

/* ── the glide ─────────────────────────────────────────
 * One flat layer per list follows the hovered (or keyboard-focused) row. It is
 * the list's first child, so every row paints above it and the raised active
 * row simply covers it. Rows are full-width, so only y and height move — the
 * layer's width follows the rail as it opens and closes. */

const ROW_SELECTOR = '[data-sidebar="menu-button"],[data-sidebar="menu-sub-button"]';
const GLIDE_TRANSITION =
  "transform 220ms cubic-bezier(0.23,1,0.32,1), height 220ms cubic-bezier(0.23,1,0.32,1), opacity 150ms ease";

function useRowGlide(inset = "inset-x-0") {
  const listRef = React.useRef<HTMLUListElement>(null);
  const layerRef = React.useRef<HTMLLIElement>(null);
  const shown = React.useRef(false);

  const hide = React.useCallback(() => {
    shown.current = false;
    if (layerRef.current) layerRef.current.style.opacity = "0";
  }, []);

  const show = React.useCallback((target: EventTarget | null) => {
    const list = listRef.current;
    const layer = layerRef.current;
    if (!list || !layer || !(target instanceof Element)) return;
    const row = target.closest<HTMLElement>(ROW_SELECTOR);
    if (!row) return;
    // rows of a nested sub-menu belong to that list's own glide; step aside
    if (row.closest("ul") !== list) return hide();
    if (row.matches(":disabled,[aria-disabled=true],[data-disabled]")) return;

    let top = 0;
    let el: HTMLElement | null = row;
    while (el && el !== list) {
      top += el.offsetTop;
      el = el.offsetParent as HTMLElement | null;
    }

    const style = layer.style;
    if (!shown.current) style.transition = "none";
    style.transform = `translateY(${top}px)`;
    style.height = `${row.offsetHeight}px`;
    if (!shown.current) {
      void layer.offsetWidth; // commit the snap before re-enabling the glide
      style.transition = GLIDE_TRANSITION;
    }
    style.opacity = "1";
    shown.current = true;
  }, [hide]);

  const handlers = {
    onPointerOver: (event: React.PointerEvent<HTMLUListElement>) => {
      if (event.pointerType !== "touch") show(event.target);
    },
    onPointerLeave: hide,
    onFocus: (event: React.FocusEvent<HTMLUListElement>) => {
      if (event.target instanceof Element && event.target.matches(":focus-visible")) show(event.target);
    },
    onBlur: (event: React.FocusEvent<HTMLUListElement>) => {
      if (!listRef.current?.contains(event.relatedTarget as Node | null)) hide();
    },
  };

  const layer = (
    <li
      ref={layerRef}
      aria-hidden
      data-slot="sidebar-menu-glide"
      className={cn("pointer-events-none absolute top-0 h-0 rounded-control bg-hover-2 opacity-0", inset)}
    />
  );

  return { listRef, handlers, layer };
}

function composeHandler<E>(theirs: ((event: E) => void) | undefined, ours: (event: E) => void) {
  return (event: E) => {
    theirs?.(event);
    ours(event);
  };
}

function SidebarMenu({
  className,
  children,
  onPointerOver,
  onPointerLeave,
  onFocus,
  onBlur,
  ...props
}: React.ComponentProps<"ul">) {
  const { listRef, handlers, layer } = useRowGlide();
  return (
    <ul
      ref={listRef}
      data-slot="sidebar-menu"
      data-sidebar="menu"
      className={cn("relative flex w-full min-w-0 flex-col gap-1", className)}
      onPointerOver={composeHandler(onPointerOver, handlers.onPointerOver)}
      onPointerLeave={composeHandler(onPointerLeave, handlers.onPointerLeave)}
      onFocus={composeHandler(onFocus, handlers.onFocus)}
      onBlur={composeHandler(onBlur, handlers.onBlur)}
      {...props}
    >
      {layer}
      {children}
    </ul>
  );
}

function SidebarMenuItem({ className, ...props }: React.ComponentProps<"li">) {
  return (
    <li data-slot="sidebar-menu-item" data-sidebar="menu-item" className={cn("group/menu-item relative", className)} {...props} />
  );
}

const sidebarMenuButtonVariants = cva(
  [
    "peer/menu-button group/menu-button relative flex w-full items-center gap-2 overflow-hidden rounded-control px-2.5 text-left font-medium text-ink-2 outline-none",
    "transition-[color,background-color,box-shadow,scale] duration-150 ease-out hover:text-ink active:scale-[0.98]",
    FOCUS_RING,
    "disabled:pointer-events-none disabled:opacity-50 aria-disabled:pointer-events-none aria-disabled:opacity-50",
    "data-popup-open:bg-hover-2 data-popup-open:text-ink",
    "data-active:bg-surface data-active:text-ink data-active:shadow-btn",
    "group-has-data-[sidebar=menu-action]/menu-item:pr-8 group-has-data-[sidebar=menu-badge]/menu-item:pr-9",
    /* border-box can't shrink below its padding: drop the reserved right space on the rail */
    "group-data-[collapsible=icon]:pr-2.5!",
    "[&_svg]:size-4 [&_svg]:shrink-0 [&>span:last-child]:truncate",
    /* the first child (icon, logo, avatar) never moves; everything after it
     * fades and slides under the closing edge */
    "[&>*]:whitespace-nowrap [&>*]:transition-[opacity,translate,rotate] [&>*]:duration-180 [&>*]:ease-out",
    "group-data-[collapsible=icon]:[&>:not(:first-child)]:-translate-x-1.5 group-data-[collapsible=icon]:[&>:not(:first-child)]:opacity-0",
  ].join(" "),
  {
    variants: {
      variant: {
        default: "",
        outline: "bg-surface shadow-hairline",
      },
      size: {
        default: "h-8 text-[13px]",
        sm: "h-7 text-[12.5px]",
        lg: "h-12 px-1.5 text-[13px]",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

function SidebarMenuButton({
  render,
  isActive = false,
  variant = "default",
  size = "default",
  tooltip,
  className,
  ...props
}: useRender.ComponentProps<"button"> &
  React.ComponentProps<"button"> & {
    isActive?: boolean;
    tooltip?: string | React.ComponentProps<typeof TooltipContent>;
  } & VariantProps<typeof sidebarMenuButtonVariants>) {
  const { isMobile, state } = useSidebar();
  const comp = useRender({
    defaultTagName: "button",
    props: mergeProps<"button">({ className: cn(sidebarMenuButtonVariants({ variant, size }), className) }, props),
    render: !tooltip ? render : <TooltipTrigger render={render} />,
    state: {
      slot: "sidebar-menu-button",
      sidebar: "menu-button",
      size,
      active: isActive,
    },
  });

  if (!tooltip) {
    return comp;
  }

  if (typeof tooltip === "string") {
    tooltip = { children: tooltip };
  }

  return (
    <Tooltip disabled={state !== "collapsed" || isMobile}>
      {comp}
      <TooltipContent side="right" align="center" sideOffset={12} {...tooltip} />
    </Tooltip>
  );
}

function SidebarMenuAction({
  className,
  render,
  showOnHover = false,
  ...props
}: useRender.ComponentProps<"button"> &
  React.ComponentProps<"button"> & {
    showOnHover?: boolean;
  }) {
  return useRender({
    defaultTagName: "button",
    props: mergeProps<"button">(
      {
        className: cn(
          "absolute top-1.5 right-1.5 flex size-5 items-center justify-center rounded-chip p-0 text-ink-3 outline-none",
          "transition-[opacity,translate,color,background-color,scale] duration-150 hover:bg-hover-2 hover:text-ink active:scale-[0.92]",
          "peer-hover/menu-button:text-ink-2 peer-data-active/menu-button:text-ink-2",
          "peer-data-[size=default]/menu-button:top-1.5 peer-data-[size=lg]/menu-button:top-3.5 peer-data-[size=sm]/menu-button:top-1",
          "after:absolute after:-inset-2 md:after:hidden [&>svg]:size-4 [&>svg]:shrink-0",
          FOCUS_RING,
          showOnHover &&
            "group-focus-within/menu-item:opacity-100 group-hover/menu-item:opacity-100 aria-expanded:opacity-100 data-popup-open:opacity-100 md:opacity-0",
          "group-data-[collapsible=icon]:pointer-events-none group-data-[collapsible=icon]:-translate-x-1.5 group-data-[collapsible=icon]:opacity-0!",
          className,
        ),
      },
      props,
    ),
    render,
    state: {
      slot: "sidebar-menu-action",
      sidebar: "menu-action",
    },
  });
}

/* counts: quiet tabular ink-3 text, no pill; fades out with the labels */
function SidebarMenuBadge({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-menu-badge"
      data-sidebar="menu-badge"
      className={cn(
        "pointer-events-none absolute top-1.5 right-1.5 flex h-5 min-w-5 items-center justify-end px-1 text-[12px] font-medium text-ink-3 tabular-nums select-none",
        "transition-[opacity,translate] duration-120 ease-out",
        "peer-data-[size=default]/menu-button:top-1.5 peer-data-[size=lg]/menu-button:top-3.5 peer-data-[size=sm]/menu-button:top-1",
        "peer-hover/menu-button:text-ink-2 peer-data-active/menu-button:text-ink-2",
        "group-data-[collapsible=icon]:-translate-x-1.5 group-data-[collapsible=icon]:opacity-0",
        className,
      )}
      {...props}
    />
  );
}

/* deterministic 50–90% width per instance (no Math.random, so SSR matches) */
function useSkeletonWidth() {
  const id = React.useId();
  let hash = 0;
  for (let i = 0; i < id.length; i++) hash = (hash * 31 + id.charCodeAt(i)) >>> 0;
  return `${(hash % 40) + 50}%`;
}

function SidebarMenuSkeleton({
  className,
  showIcon = false,
  ...props
}: React.ComponentProps<"div"> & {
  showIcon?: boolean;
}) {
  const width = useSkeletonWidth();

  return (
    <div
      data-slot="sidebar-menu-skeleton"
      data-sidebar="menu-skeleton"
      className={cn("flex h-8 items-center gap-2 rounded-control px-2.5", className)}
      {...props}
    >
      {showIcon && <Skeleton className="size-4 rounded-[5px]" data-sidebar="menu-skeleton-icon" />}
      <Skeleton
        className={cn("h-3.5 max-w-(--skeleton-width) flex-1 rounded-[5px]", COPY_MOTION, COPY_HIDDEN)}
        data-sidebar="menu-skeleton-text"
        style={{ "--skeleton-width": width } as React.CSSProperties}
      />
    </div>
  );
}

/* the rule sits under the parent's icon (10px inset + half a 16px icon) */
function SidebarMenuSub({
  className,
  children,
  onPointerOver,
  onPointerLeave,
  onFocus,
  onBlur,
  ...props
}: React.ComponentProps<"ul">) {
  const { listRef, handlers, layer } = useRowGlide("right-0 left-2");
  return (
    <ul
      ref={listRef}
      data-slot="sidebar-menu-sub"
      data-sidebar="menu-sub"
      className={cn(
        "relative mt-1 ml-[17.5px] flex min-w-0 flex-col gap-1 border-l border-line py-0.5 pl-2 group-data-[collapsible=icon]:hidden",
        className,
      )}
      onPointerOver={composeHandler(onPointerOver, handlers.onPointerOver)}
      onPointerLeave={composeHandler(onPointerLeave, handlers.onPointerLeave)}
      onFocus={composeHandler(onFocus, handlers.onFocus)}
      onBlur={composeHandler(onBlur, handlers.onBlur)}
      {...props}
    >
      {layer}
      {children}
    </ul>
  );
}

function SidebarMenuSubItem({ className, ...props }: React.ComponentProps<"li">) {
  return (
    <li
      data-slot="sidebar-menu-sub-item"
      data-sidebar="menu-sub-item"
      className={cn("group/menu-sub-item relative", className)}
      {...props}
    />
  );
}

function SidebarMenuSubButton({
  render,
  size = "md",
  isActive = false,
  className,
  ...props
}: useRender.ComponentProps<"a"> &
  React.ComponentProps<"a"> & {
    size?: "sm" | "md";
    isActive?: boolean;
  }) {
  return useRender({
    defaultTagName: "a",
    props: mergeProps<"a">(
      {
        className: cn(
          "relative flex h-7 w-full min-w-0 items-center gap-2 overflow-hidden rounded-[7px] px-2 text-ink-2 outline-none",
          "transition-[color,background-color,box-shadow,scale] duration-150 ease-out hover:text-ink active:scale-[0.98]",
          FOCUS_RING,
          "disabled:pointer-events-none disabled:opacity-50 aria-disabled:pointer-events-none aria-disabled:opacity-50",
          "data-[size=md]:text-[13px] data-[size=sm]:text-[12px]",
          "data-active:bg-surface data-active:font-medium data-active:text-ink data-active:shadow-btn",
          "group-data-[collapsible=icon]:hidden [&>span:last-child]:truncate [&>svg]:size-3.5 [&>svg]:shrink-0",
          className,
        ),
      },
      props,
    ),
    render,
    state: {
      slot: "sidebar-menu-sub-button",
      sidebar: "menu-sub-button",
      size,
      active: isActive,
    },
  });
}

export {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupAction,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInput,
  SidebarInset,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarMenuSkeleton,
  SidebarMenuSub,
  SidebarMenuSubButton,
  SidebarMenuSubItem,
  SidebarProvider,
  SidebarRail,
  SidebarSeparator,
  SidebarTrigger,
  useSidebar,
};
