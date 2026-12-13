"use client";

import * as React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { Alert02Icon, CancelCircleIcon, CheckmarkCircle02Icon, InformationCircleIcon } from "@hugeicons/core-free-icons";
import { useTheme } from "next-themes";
import { Toaster as Sonner, type ToasterProps } from "sonner";

import { Spinner } from "@/components/ui/spinner";

/* Sonner, dressed as one of our cards: surface, overlay shadow, card radius,
 * 13px type. Status icons carry the only color. */
const Toaster = ({ toastOptions, ...props }: ToasterProps) => {
  const { theme = "system" } = useTheme();

  return (
    <Sonner
      theme={theme as ToasterProps["theme"]}
      className="toaster group"
      icons={{
        success: <HugeiconsIcon icon={CheckmarkCircle02Icon} size={16} strokeWidth={2} className="text-green" />,
        info: <HugeiconsIcon icon={InformationCircleIcon} size={16} strokeWidth={2} className="text-brand" />,
        warning: <HugeiconsIcon icon={Alert02Icon} size={16} strokeWidth={2} className="text-orange" />,
        error: <HugeiconsIcon icon={CancelCircleIcon} size={16} strokeWidth={2} className="text-red" />,
        loading: <Spinner className="size-4 text-ink-2" />,
      }}
      style={
        {
          "--normal-bg": "var(--surface)",
          "--normal-text": "var(--ink)",
          "--normal-border": "transparent",
          "--border-radius": "var(--radius-card)",
          "--width": "340px",
        } as React.CSSProperties
      }
      toastOptions={{
        ...toastOptions,
        classNames: {
          toast: "shadow-overlay! px-3! py-2.5! gap-2.5! text-[13px]! font-sans! items-start!",
          title: "text-[13px]! font-medium! leading-5! text-ink!",
          description: "text-[12.5px]! leading-[1.45]! text-ink-2!",
          icon: "mt-0.5! size-4! m-0!",
          content: "gap-0.5!",
          actionButton:
            "h-6! rounded-full! bg-ink! px-2.5! text-[12px]! font-medium! text-canvas! transition-opacity! hover:opacity-90! self-center!",
          cancelButton: "h-6! rounded-full! bg-hover-2! px-2.5! text-[12px]! font-medium! text-ink! self-center!",
          closeButton: "border-0! bg-surface! text-ink-2! shadow-btn! hover:bg-hover! hover:text-ink!",
          ...toastOptions?.classNames,
        },
      }}
      {...props}
    />
  );
};

export { Toaster };
