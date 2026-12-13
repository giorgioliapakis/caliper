import * as React from "react";
import Link from "next/link";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { WifiDisconnected01Icon } from "@hugeicons/core-free-icons";

import { StatusPage } from "@/components/blocks/status-page";
import { Button } from "@/components/ui/button";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import type { Problem } from "@/lib/caliper";
import { API_URL } from "@/lib/caliper";
import { cn } from "@/lib/utils";

/* Inline command, e.g. `caliper fit …`, set off from prose. */
export function Cmd({ className, ...props }: React.ComponentProps<"code">) {
  return (
    <code
      className={cn(
        "rounded-chip bg-inset px-1.5 py-0.5 font-mono text-[12px] whitespace-nowrap text-ink shadow-hairline",
        className,
      )}
      {...props}
    />
  );
}

/* The page can't load because the API is down or answered with an error. */
export function ApiProblem({
  unreachable,
  errors,
  path,
}: {
  unreachable: boolean;
  errors: Problem[];
  /** the page to reload */
  path: string;
}) {
  const first = errors[0];
  return (
    <StatusPage
      variant="error"
      className="min-h-full"
      code={unreachable ? "API" : "Error"}
      label={unreachable ? "Unreachable" : (first?.code ?? "Error")}
      path={API_URL.replace(/^https?:\/\//, "")}
      icon={unreachable ? WifiDisconnected01Icon : undefined}
      title={unreachable ? "Can't reach the Caliper API" : (first?.message ?? "The API returned an error")}
      description={
        unreachable ? (
          <>
            This page reads from the Caliper service. Start it with <Cmd>uv run caliper serve --port 8700</Cmd>, then
            reload.
          </>
        ) : (
          (first?.hint ?? "Try again in a moment. If it keeps happening, check the service logs.")
        )
      }
      meta={unreachable ? "Set CALIPER_API_URL if the service runs somewhere else." : undefined}
    >
      <Button variant="primary" render={<Link href={path} />} nativeButton={false}>
        Reload
      </Button>
    </StatusPage>
  );
}

/* Nothing to show yet, and the next step in plain English. */
export function NoData({
  icon,
  title,
  children,
  action,
  className,
}: {
  icon: IconSvgElement;
  title: React.ReactNode;
  children: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <Empty className={cn("border border-dashed", className)}>
      <EmptyHeader>
        <EmptyMedia variant="icon">
          <HugeiconsIcon icon={icon} strokeWidth={1.8} />
        </EmptyMedia>
        <EmptyTitle>{title}</EmptyTitle>
        <EmptyDescription>{children}</EmptyDescription>
      </EmptyHeader>
      {action && <EmptyContent>{action}</EmptyContent>}
    </Empty>
  );
}
