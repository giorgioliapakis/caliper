"use client";

import * as React from "react";
import { OTPInput, OTPInputContext } from "input-otp";
import { HugeiconsIcon } from "@hugeicons/react";
import { MinusSignIcon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

function InputOTP({
  className,
  containerClassName,
  ...props
}: React.ComponentProps<typeof OTPInput> & {
  containerClassName?: string;
}) {
  return (
    <OTPInput
      data-slot="input-otp"
      containerClassName={cn("flex items-center gap-2 has-disabled:opacity-50", containerClassName)}
      spellCheck={false}
      className={cn("disabled:cursor-not-allowed", className)}
      {...props}
    />
  );
}

function InputOTPGroup({ className, ...props }: React.ComponentProps<"div">) {
  return <div data-slot="input-otp-group" className={cn("flex items-center gap-1.5", className)} {...props} />;
}

/* Each slot is its own small field tile. The active one takes the brand
 * halo, and characters pop in as they're typed. */
function InputOTPSlot({
  index,
  className,
  ...props
}: React.ComponentProps<"div"> & {
  index: number;
}) {
  const inputOTPContext = React.useContext(OTPInputContext);
  const { char, hasFakeCaret, isActive } = inputOTPContext?.slots[index] ?? {};

  return (
    <div
      data-slot="input-otp-slot"
      data-active={isActive}
      data-filled={!!char}
      className={cn(
        `relative flex h-9 w-8 items-center justify-center rounded-control bg-surface text-[15px] font-medium text-ink tabular-nums
         shadow-btn transition-[box-shadow,background-color] duration-150 ease-out outline-none
         data-[active=true]:z-10 data-[active=true]:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]
         data-[active=true]:aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]`,
        className,
      )}
      {...props}
    >
      {char && (
        <span key={char} className="animate-pop-in">
          {char}
        </span>
      )}
      {hasFakeCaret && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <div className="h-4 w-px animate-[caret-blink_1s_step-end_infinite] rounded-full bg-ink" />
        </div>
      )}
    </div>
  );
}

function InputOTPSeparator({ ...props }: React.ComponentProps<"div">) {
  return (
    <div data-slot="input-otp-separator" role="separator" className="text-ink-3" {...props}>
      <HugeiconsIcon icon={MinusSignIcon} size={14} strokeWidth={2} />
    </div>
  );
}

export { InputOTP, InputOTPGroup, InputOTPSlot, InputOTPSeparator };
