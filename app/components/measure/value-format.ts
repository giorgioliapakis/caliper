/* A serialisable number format, so Server Components can configure the
 * measurement components (functions can't cross the server/client boundary). */

export type ValueFormat =
  | { style: "multiple"; digits?: number }
  | { style: "currency"; currency: string; signed?: boolean; compact?: boolean }
  | { style: "number"; digits?: number; signed?: boolean }
  | { style: "percent"; digits?: number; signed?: boolean };

export type ValueFormatter = ValueFormat | ((value: number) => string);

const sign = (v: number, signed?: boolean) => (v < 0 ? "−" : signed && v > 0 ? "+" : "");

export function formatValue(value: number, format: ValueFormatter = { style: "number", digits: 2 }): string {
  if (typeof format === "function") return format(value);
  const abs = Math.abs(value);
  switch (format.style) {
    case "multiple":
      return `${sign(value)}${abs.toFixed(format.digits ?? 1)}×`;
    case "currency":
      return `${sign(value, format.signed)}${new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: format.currency,
        maximumFractionDigits: format.compact ? 1 : 0,
        notation: format.compact ? "compact" : "standard",
      }).format(abs)}`;
    case "percent":
      return `${sign(value, format.signed)}${(abs * 100).toFixed(format.digits ?? 0)}%`;
    default:
      return `${sign(value, format.signed)}${abs.toFixed(format.digits ?? 2)}`;
  }
}
