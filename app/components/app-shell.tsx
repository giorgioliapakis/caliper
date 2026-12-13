"use client";

import { useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useTheme } from "next-themes";
import { toast } from "sonner";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Add01Icon,
  ArrowDown01Icon,
  CommandIcon,
  ComputerIcon,
  HelpCircleIcon,
  KeyboardIcon,
  Logout03Icon,
  Moon02Icon,
  Search01Icon,
  Settings01Icon,
  Sun03Icon,
  UserIcon,
} from "@hugeicons/core-free-icons";

import { Avatar, AvatarBadge, AvatarFallback } from "@/components/ui/avatar";
import { Breadcrumb, BreadcrumbItem, BreadcrumbList, BreadcrumbPage } from "@/components/ui/breadcrumb";
import { Button } from "@/components/ui/button";
import {
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
} from "@/components/ui/command";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Kbd, KbdGroup } from "@/components/ui/kbd";
import { Separator } from "@/components/ui/separator";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarRail,
  SidebarTrigger,
  useSidebar,
} from "@/components/ui/sidebar";
import { Tooltip, TooltipContent, TooltipKbd, TooltipTrigger } from "@/components/ui/tooltip";
import { signOut } from "@/app/session-actions";
import { NAV, SITE, navItemFor } from "@/lib/site";

export type ShellUser = { name: string; email: string };
export type ShellContext = {
  user: ShellUser;
  workspace: string;
  /** a count shown beside a nav item, keyed by href (pending approvals) */
  badges?: Record<string, number>;
};

const AVATAR_COLOR = "oklch(0.62 0.16 262)";
const initials = (name: string) =>
  name
    .split(/[\s@._-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]!.toUpperCase())
    .join("");

function useMounted() {
  return useSyncExternalStore(
    () => () => {},
    () => true,
    () => false,
  );
}

/* ── sidebar ───────────────────────────────────────── */

function WorkspaceMenu({ workspace }: { workspace: string }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger render={<SidebarMenuButton size="lg" tooltip={workspace} />}>
        <span className="flex size-6 shrink-0 items-center justify-center rounded-[7px] bg-ink text-[12px] font-semibold text-canvas">
          {SITE.name[0]}
        </span>
        <span className="grid min-w-0 flex-1 leading-4">
          <span className="truncate text-[13.5px] font-semibold tracking-[-0.01em] text-ink">{workspace}</span>
          <span className="truncate text-[11.5px] font-normal text-ink-3">{SITE.plan}</span>
        </span>
        <HugeiconsIcon icon={ArrowDown01Icon} strokeWidth={2} className="size-3.5! text-ink-3" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-60">
        <DropdownMenuLabel>Workspaces</DropdownMenuLabel>
        <DropdownMenuRadioGroup value="current">
          <DropdownMenuRadioItem value="current">{workspace}</DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
        <DropdownMenuSeparator />
        <DropdownMenuItem
          onClick={() =>
            toast("New workspace", { description: "Create one with `caliper workspace create <id>`, then set CALIPER_WORKSPACE." })
          }
        >
          <HugeiconsIcon icon={Add01Icon} strokeWidth={1.8} />
          New workspace
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function AppSidebar({ workspace, badges }: { workspace: string; badges?: Record<string, number> }) {
  const pathname = usePathname();
  const { isMobile, setOpenMobile } = useSidebar();
  const active = navItemFor(pathname);

  return (
    <Sidebar collapsible="icon" variant="inset">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <WorkspaceMenu workspace={workspace} />
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup role="navigation" aria-label="Main">
          <SidebarMenu>
            {NAV.map((item) => {
              const isActive = item === active;
              return (
                <SidebarMenuItem key={item.href}>
                  <SidebarMenuButton
                    isActive={isActive}
                    aria-current={isActive ? "page" : undefined}
                    tooltip={item.title}
                    render={<Link href={item.href} onClick={() => isMobile && setOpenMobile(false)} />}
                  >
                    <HugeiconsIcon icon={item.icon} strokeWidth={isActive ? 2 : 1.8} />
                    <span>{item.title}</span>
                  </SidebarMenuButton>
                  {badges?.[item.href] ? (
                    <SidebarMenuBadge aria-label={`${badges[item.href]} waiting`}>{badges[item.href]}</SidebarMenuBadge>
                  ) : null}
                </SidebarMenuItem>
              );
            })}
          </SidebarMenu>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton
              tooltip="Help & support"
              className="font-normal text-ink-2"
              render={<a href="https://github.com/giorgioliapakis/caliper" target="_blank" rel="noreferrer" />}
            >
              <HugeiconsIcon icon={HelpCircleIcon} strokeWidth={1.8} />
              <span>Help & support</span>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  );
}

/* ── top bar ───────────────────────────────────────── */

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const dark = useMounted() && resolvedTheme === "dark";
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Button
            variant="quiet"
            size="icon-sm"
            aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
            onClick={() => setTheme(dark ? "light" : "dark")}
          />
        }
      >
        <HugeiconsIcon icon={dark ? Sun03Icon : Moon02Icon} size={16} strokeWidth={1.8} />
      </TooltipTrigger>
      <TooltipContent>{dark ? "Light mode" : "Dark mode"}</TooltipContent>
    </Tooltip>
  );
}

function UserMenu({ user }: { user: ShellUser }) {
  const router = useRouter();
  const { theme, setTheme } = useTheme();
  const mounted = useMounted();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={
          <button
            type="button"
            aria-label="Account menu"
            className="rounded-full outline-none transition-transform duration-150 focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)] active:scale-[0.94]"
          />
        }
      >
        <Avatar size="sm" className="size-7">
          <AvatarFallback color={AVATAR_COLOR} className="text-[11px]">
            {initials(user.name)[0]}
          </AvatarFallback>
          <AvatarBadge aria-label="Online" />
        </Avatar>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-60">
        <div className="flex items-center gap-2.5 px-2 py-2">
          <Avatar>
            <AvatarFallback color={AVATAR_COLOR}>{initials(user.name)}</AvatarFallback>
          </Avatar>
          <div className="min-w-0">
            <div className="truncate text-[13px] font-medium text-ink">{user.name}</div>
            <div className="truncate text-[12px] text-ink-3">{user.email}</div>
          </div>
        </div>
        <DropdownMenuSeparator />
        <DropdownMenuGroup>
          <DropdownMenuItem onClick={() => router.push("/settings")}>
            <HugeiconsIcon icon={UserIcon} strokeWidth={1.8} />
            Profile
          </DropdownMenuItem>
          <DropdownMenuItem onClick={() => router.push("/settings")}>
            <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.8} />
            Settings
            <DropdownMenuShortcut>⌘,</DropdownMenuShortcut>
          </DropdownMenuItem>
          <DropdownMenuSub>
            <DropdownMenuSubTrigger>
              <HugeiconsIcon icon={ComputerIcon} strokeWidth={1.8} />
              Theme
            </DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="w-36">
              <DropdownMenuRadioGroup value={mounted ? theme : undefined} onValueChange={setTheme}>
                <DropdownMenuRadioItem value="light">Light</DropdownMenuRadioItem>
                <DropdownMenuRadioItem value="dark">Dark</DropdownMenuRadioItem>
                <DropdownMenuRadioItem value="system">System</DropdownMenuRadioItem>
              </DropdownMenuRadioGroup>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
          <DropdownMenuItem onClick={() => toast("Shortcuts", { description: "⌘K search · ⌘B sidebar" })}>
            <HugeiconsIcon icon={KeyboardIcon} strokeWidth={1.8} />
            Keyboard shortcuts
          </DropdownMenuItem>
        </DropdownMenuGroup>
        <DropdownMenuSeparator />
        <DropdownMenuItem variant="destructive" onClick={() => void signOut()}>
          <HugeiconsIcon icon={Logout03Icon} strokeWidth={1.8} />
          Sign out
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function CommandMenu({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const router = useRouter();
  const { resolvedTheme, setTheme } = useTheme();
  const run = (fn: () => void) => {
    onOpenChange(false);
    fn();
  };
  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Command menu" description="Jump to a page or run an action">
      <CommandInput placeholder="Search pages and actions…" />
      <CommandList>
        <CommandEmpty>Nothing matches that.</CommandEmpty>
        <CommandGroup heading="Go to">
          {NAV.map((item) => (
            <CommandItem
              key={item.href}
              value={`${item.title} ${item.keywords ?? ""}`}
              onSelect={() => run(() => router.push(item.href))}
            >
              <HugeiconsIcon icon={item.icon} strokeWidth={1.8} />
              {item.title}
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandSeparator />
        <CommandGroup heading="Actions">
          <CommandItem
            value="Toggle theme dark light"
            onSelect={() => run(() => setTheme(resolvedTheme === "dark" ? "light" : "dark"))}
          >
            <HugeiconsIcon icon={resolvedTheme === "dark" ? Sun03Icon : Moon02Icon} strokeWidth={1.8} />
            Toggle theme
          </CommandItem>
          <CommandItem value="Sign out log out" onSelect={() => run(() => void signOut())}>
            <HugeiconsIcon icon={Logout03Icon} strokeWidth={1.8} />
            Sign out
          </CommandItem>
        </CommandGroup>
      </CommandList>
    </CommandDialog>
  );
}

function SidebarToggle() {
  const { state, isMobile } = useSidebar();
  return (
    <Tooltip>
      <TooltipTrigger render={<SidebarTrigger className="-ml-1" />} />
      <TooltipContent side="bottom">
        {isMobile ? "Open navigation" : state === "expanded" ? "Collapse sidebar" : "Expand sidebar"}
        <TooltipKbd>⌘</TooltipKbd>
        <TooltipKbd>B</TooltipKbd>
      </TooltipContent>
    </Tooltip>
  );
}

/* ── shell ─────────────────────────────────────────── */

export function AppShell({
  defaultSidebarOpen = true,
  context,
  children,
}: {
  defaultSidebarOpen?: boolean;
  context: ShellContext;
  children: ReactNode;
}) {
  const pathname = usePathname();
  const [commandOpen, setCommandOpen] = useState(false);
  const page = navItemFor(pathname);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() === "k" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        setCommandOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <SidebarProvider defaultOpen={defaultSidebarOpen} className="h-dvh min-h-0 overflow-hidden bg-canvas text-ink">
      <AppSidebar workspace={context.workspace} badges={context.badges} />

      <SidebarInset className="min-h-0 overflow-hidden">
        <header className="flex h-12 shrink-0 items-center gap-2 border-b border-line px-3 sm:px-4">
          <SidebarToggle />
          <Separator orientation="vertical" className="mr-1 h-4!" />
          <Breadcrumb className="min-w-0">
            <BreadcrumbList className="flex-nowrap">
              <BreadcrumbItem>
                <BreadcrumbPage>{page?.title ?? SITE.name}</BreadcrumbPage>
              </BreadcrumbItem>
            </BreadcrumbList>
          </Breadcrumb>

          <div className="ml-auto flex items-center gap-1">
            <button
              type="button"
              onClick={() => setCommandOpen(true)}
              className="mr-1 hidden h-8 w-60 items-center gap-2 rounded-control bg-field px-2.5 text-left text-[13px] text-ink-3 shadow-hairline outline-none transition-colors duration-150 hover:text-ink-2 focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)] md:flex"
            >
              <HugeiconsIcon icon={Search01Icon} size={15} strokeWidth={2} />
              <span className="flex-1 truncate">Search or jump to…</span>
              <KbdGroup>
                <Kbd>⌘</Kbd>
                <Kbd>K</Kbd>
              </KbdGroup>
            </button>
            <Button
              variant="quiet"
              size="icon-sm"
              className="md:hidden"
              aria-label="Search"
              onClick={() => setCommandOpen(true)}
            >
              <HugeiconsIcon icon={CommandIcon} size={16} strokeWidth={1.8} />
            </Button>
            <ThemeToggle />
            <Separator orientation="vertical" className="mx-1.5 h-4!" />
            <UserMenu user={context.user} />
          </div>
        </header>

        <main className="relative min-h-0 flex-1 overflow-y-auto">{children}</main>
      </SidebarInset>

      <CommandMenu open={commandOpen} onOpenChange={setCommandOpen} />
    </SidebarProvider>
  );
}
