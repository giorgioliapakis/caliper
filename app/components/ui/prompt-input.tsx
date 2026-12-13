"use client";

import { ArrowUp02Icon, StopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import * as React from "react";

import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * The controlled chat composer, in PromptBar's shape: a soft
 * rounded field that grows with the draft, your controls on
 * the left of its bottom row and a tactile ink send square on
 * the right that turns into stop while a reply streams.
 * Enter sends, Shift+Enter breaks the line.
 * ───────────────────────────────────────────────────────── */

const MIN_HEIGHT = 28;

type PromptInputProps = Omit<
  React.ComponentProps<"form">,
  "onSubmit" | "children"
> & {
  value: string;
  onValueChange: (value: string) => void;
  /** fired on Enter or the send button, only when the trimmed draft isn't empty */
  onSubmit: (value: string) => void;
  /** shown as the stop button while `streaming` */
  onStop?: () => void;
  /** a reply is in flight: sending is blocked and the send square becomes stop */
  streaming?: boolean;
  disabled?: boolean;
  placeholder?: string;
  /** controls on the left of the bottom row (model picker, attach) */
  tools?: React.ReactNode;
  /** the field grows to this height, then scrolls */
  maxHeight?: number;
  autoFocus?: boolean;
  "aria-label"?: string;
};

function PromptInput({
  value,
  onValueChange,
  onSubmit,
  onStop,
  streaming = false,
  disabled = false,
  placeholder = "Ask anything…",
  tools,
  maxHeight = 168,
  autoFocus,
  "aria-label": ariaLabel = "Message",
  className,
  ...props
}: PromptInputProps) {
  const inputRef = React.useRef<HTMLTextAreaElement>(null);
  const canSend = !disabled && !streaming && value.trim().length > 0;

  /* grow with the draft, then scroll */
  React.useLayoutEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    input.style.height = "0px";
    const height = input.scrollHeight;
    input.style.height = `${Math.min(Math.max(height, MIN_HEIGHT), maxHeight)}px`;
    input.style.overflowY = height > maxHeight ? "auto" : "hidden";
  }, [value, maxHeight]);

  const submit = () => {
    if (canSend) onSubmit(value.trim());
  };

  return (
    <form
      data-slot="prompt-input"
      data-streaming={streaming || undefined}
      data-disabled={disabled || undefined}
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
      className={cn(
        // style-ok: PromptBar's composer surface; the border is what darkens on focus
        "flex flex-col gap-1.5 rounded-window border border-line bg-surface p-1.5 shadow-card transition-[border-color] duration-150 focus-within:border-line-strong",
        disabled && "opacity-70",
        className,
      )}
      {...props}
    >
      <textarea
        ref={inputRef}
        data-slot="prompt-input-textarea"
        rows={1}
        value={value}
        disabled={disabled}
        // oxlint-disable-next-line jsx-a11y/no-autofocus -- opt-in, for composers that are the page's only input
        autoFocus={autoFocus}
        onChange={(event) => onValueChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            submit();
          }
        }}
        placeholder={placeholder}
        aria-label={ariaLabel}
        className="min-h-7 w-full min-w-0 resize-none bg-transparent px-2 py-[5px] text-[13px] leading-[18px] [overflow-wrap:anywhere] text-ink outline-none placeholder:text-ink-3 disabled:cursor-not-allowed"
      />
      <div className="flex items-center gap-1">
        <div className="flex min-w-0 items-center gap-1">{tools}</div>
        {streaming ? (
          <button
            type="button"
            data-slot="prompt-input-stop"
            aria-label="Stop generating"
            onClick={onStop}
            className="ml-auto flex size-7 shrink-0 items-center justify-center rounded-control bg-ink text-canvas transition-transform duration-150 outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand active:scale-[0.94]"
          >
            <HugeiconsIcon icon={StopIcon} size={13} strokeWidth={2.4} />
          </button>
        ) : (
          <button
            type="submit"
            data-slot="prompt-input-submit"
            aria-label="Send"
            disabled={!canSend}
            className={cn(
              "ml-auto flex size-7 shrink-0 items-center justify-center rounded-control transition-[background-color,color,transform] duration-150 outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand enabled:active:scale-[0.94] disabled:cursor-not-allowed",
              canSend ? "bg-ink text-canvas" : "bg-line-strong text-ink-2",
            )}
          >
            <HugeiconsIcon icon={ArrowUp02Icon} size={16} strokeWidth={2.2} />
          </button>
        )}
      </div>
    </form>
  );
}

export { PromptInput, type PromptInputProps };
