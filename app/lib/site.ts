import {
  ChartLineData02Icon,
  CheckmarkBadge01Icon,
  DashboardSquare01Icon,
  DatabaseIcon,
  SecurityCheckIcon,
  Settings01Icon,
  TestTube01Icon,
} from "@hugeicons/core-free-icons";

/* One place for the app's name and navigation. The sidebar, breadcrumb and
 * ⌘K palette all read from here, so adding a page is one line. */
export const SITE = {
  name: "Caliper",
  description: "Marketing measurement you can trust",
  workspace: "Caliper",
  plan: "Self-hosted",
};

export type NavItem = { title: string; href: string; icon: typeof DashboardSquare01Icon; keywords?: string };

export const NAV: NavItem[] = [
  { title: "Overview", href: "/", icon: DashboardSquare01Icon, keywords: "home dashboard what changed" },
  { title: "Channels", href: "/channels", icon: ChartLineData02Icon, keywords: "roi return readiness media" },
  { title: "Approvals", href: "/approvals", icon: CheckmarkBadge01Icon, keywords: "proposals decisions approve reject" },
  { title: "Trust", href: "/trust", icon: SecurityCheckIcon, keywords: "grades trust report robustness backtest" },
  { title: "Experiments", href: "/experiments", icon: TestTube01Icon, keywords: "geo tests holdout design readout guard leak" },
  { title: "Data health", href: "/data-health", icon: DatabaseIcon, keywords: "freshness coverage spend kpi" },
  { title: "Settings", href: "/settings", icon: Settings01Icon, keywords: "caps workspace members limits" },
];

export function navItemFor(pathname: string) {
  return NAV.find((item) => (item.href === "/" ? pathname === "/" : pathname.startsWith(item.href)));
}
