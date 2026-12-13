import { clsx, type ClassValue } from "clsx";
import { extendTailwindMerge } from "tailwind-merge";

/* Teach tailwind-merge the foundation's custom scales so overrides like
 * cn("shadow-btn", "shadow-none") or cn("rounded-control", "rounded-full")
 * resolve to the last class instead of keeping both. */
const twMerge = extendTailwindMerge({
  extend: {
    theme: {
      shadow: ["hairline", "btn", "card", "raised", "overlay", "inset-field"],
      radius: ["chip", "control", "card", "window"],
      ease: ["out-strong", "in-out-strong", "link"],
    },
    // the primitive-* padding utilities are paddings: cn("primitive-card-pad", "p-0") → "p-0"
    classGroups: {
      p: ["primitive-card-pad", "primitive-card-bar", "primitive-card-footer", "primitive-table-cell"],
    },
  },
});

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
