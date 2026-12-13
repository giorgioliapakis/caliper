#!/usr/bin/env node
/* ─────────────────────────────────────────────────────────
 * CHECK STYLE
 * Keeps new code on Caliper UI's scale (see STYLE.md). Flags values
 * that make a product drift: off-scale radii, raw palette colours,
 * off-scale type and timings, overshooting easing, Radix/other icon
 * libraries, loud status pills in tables.
 *
 *   node scripts/check-style.mjs            check the default paths
 *   node scripts/check-style.mjs app/x.tsx  check specific files/folders
 *   node scripts/check-style.mjs --fix      also rewrite exact token matches (rounded-[8px] → rounded-control)
 *
 * errors fail the run (exit 1); warnings are advice.
 * Escape hatch for a deliberate exception, on the line or the line above:
 *   // style-ok: <why>        or        {/* style-ok: <why> *\/}
 * or around a block (e.g. a multi-line class string):
 *   /* style-ok-start: <why> *\/  …  /* style-ok-end *\/
 * ───────────────────────────────────────────────────────── */
import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const LIBRARY = fs.existsSync(path.join(ROOT, "registry/giorgio"));

/* ── the scale (STYLE.md → "Canonical scale") ── */
const RADIUS_TOKENS = { 6: "rounded-chip", 8: "rounded-control", 10: "rounded-card", 14: "rounded-window" };
/* small nested radii (inner = outer − inset): swatches 4, checkbox/kbd/buttons inside fields 5, logo tiles 7 */
const RADIUS_NESTED = [2, 3, 4, 5, 7];
const TYPE_PX = [10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 15, 17, 20, 22, 24, 28];
const DURATIONS = [0, 100, 120, 150, 180, 200, 220, 250, 280, 300, 380, 400, 450, 500];
const PALETTE_TOKEN = {
  slate: "ink / ink-2 / ink-3, line, surface, inset",
  gray: "ink / ink-2 / ink-3, line, surface, inset",
  zinc: "ink / ink-2 / ink-3, line, surface, inset",
  neutral: "ink / ink-2 / ink-3, line, surface, inset",
  stone: "ink / ink-2 / ink-3, line, surface, inset",
  red: "red / red-tint",
  rose: "red / red-tint",
  orange: "orange / orange-tint",
  amber: "orange / orange-tint",
  yellow: "orange / orange-tint",
  green: "green / green-tint",
  emerald: "green / green-tint",
  lime: "green / green-tint",
  teal: "green / green-tint",
  blue: "brand / brand-tint / brand-ink",
  sky: "brand / brand-tint / brand-ink",
  indigo: "brand / brand-tint / brand-ink",
  cyan: "brand / brand-tint / brand-ink",
  violet: "a chart colour or brand",
  purple: "a chart colour or brand",
  fuchsia: "a chart colour or brand",
  pink: "a chart colour or brand",
};
const COLOR_PREFIX = "bg|text|border|ring|fill|stroke|outline|divide|from|via|to|decoration|caret|accent|placeholder";

/* ── rules: each returns findings for one line ── */
const RULES = [
  {
    id: "radius",
    test(line) {
      const out = [];
      for (const m of line.matchAll(/\brounded(?:-[trblse]{1,2})?-\[(\d+(?:\.\d+)?)px\]/g)) {
        const token = RADIUS_TOKENS[m[1]];
        if (RADIUS_NESTED.includes(Number(m[1]))) continue;
        out.push(
          token
            ? { severity: "error", message: `${m[0]} is a token`, fix: `${m[0].replace(/-\[\d+px\]/, "")}-${token.slice(8)} (--fix)` }
            : {
                severity: "warn",
                message: `${m[0]} is off the radius scale`,
                fix: "chip 6 · control 8 · card 10 · window 14 · full; nested = outer − inset",
              },
        );
      }
      return out;
    },
  },
  {
    id: "palette",
    test(line) {
      const re = new RegExp(`\\b(?:${COLOR_PREFIX})-(${Object.keys(PALETTE_TOKEN).join("|")})-(50|[1-9]00|950)\\b`, "g");
      return [...line.matchAll(re)].map((m) => ({
        severity: "error",
        message: `${m[0]} is a raw palette colour`,
        fix: `use tokens: ${PALETTE_TOKEN[m[1]]}`,
      }));
    },
  },
  {
    id: "hex",
    test(line) {
      return [...line.matchAll(new RegExp(`\\b(?:${COLOR_PREFIX})-\\[#[0-9a-fA-F]{3,8}\\]`, "g"))].map((m) => ({
        severity: "error",
        message: `${m[0]} hardcodes a colour`,
        fix: "use a token (ink, surface, line, brand, green/orange/red…); data colours go in style={{}}",
      }));
    },
  },
  {
    id: "white-black",
    test(line) {
      return [...line.matchAll(/\b(?:bg|text|border)-(white|black)\b(?!\/)/g)].map((m) => ({
        severity: "warn",
        message: `${m[0]} won't flip in dark mode`,
        fix: m[1] === "white" ? "bg-surface / text-canvas" : "bg-ink / text-ink",
      }));
    },
  },
  {
    id: "type",
    test(line) {
      const out = [];
      for (const m of line.matchAll(/\btext-\[(\d+(?:\.\d+)?)px\]/g))
        if (!TYPE_PX.includes(Number(m[1])))
          out.push({ severity: "warn", message: `${m[0]} is off the type scale`, fix: `use ${TYPE_PX.join(" · ")}px` });
      for (const m of line.matchAll(/\btext-(xs|sm|base|lg|xl|[2-9]xl)\b/g))
        out.push({ severity: "warn", message: `${m[0]} isn't on the type scale`, fix: "body 13px, meta 12–12.5px, labels 11–11.5px, titles 14–17px" });
      return out;
    },
  },
  {
    id: "duration",
    test(line) {
      const out = [];
      for (const m of line.matchAll(/\bduration-(?:\[(\d+)ms\]|(\d+))(?![\w-])/g)) {
        const ms = Number(m[1] ?? m[2]);
        if (!DURATIONS.includes(ms))
          out.push({
            severity: "warn",
            message: `${m[0]} is off the motion scale`,
            fix: "feedback 100–150 · popups 180/120 · glides 220 · dialogs 250 · reveals 200–400",
          });
      }
      return out;
    },
  },
  {
    id: "easing",
    test(line) {
      const out = [];
      if (/\banimate-bounce\b/.test(line))
        out.push({ severity: "error", message: "animate-bounce", fix: "no bounce: use animate-pop-in / fade-up, or nothing" });
      for (const m of line.matchAll(/cubic-bezier\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)/g)) {
        const [y1, y2] = [Number(m[2]), Number(m[4])];
        if (y1 > 1.05 || y2 > 1.05 || y1 < -0.05 || y2 < -0.05)
          out.push({ severity: "error", message: `${m[0]} overshoots`, fix: "ease-out-strong / ease-in-out-strong / ease-link" });
      }
      return out;
    },
  },
  {
    id: "weight",
    test(line) {
      return [...line.matchAll(/\bfont-(bold|extrabold|black)\b/g)].map((m) => ({
        severity: "warn",
        message: `${m[0]} is heavier than the system`,
        fix: "font-medium (500); font-semibold (600) only for big titles",
      }));
    },
  },
  {
    id: "ring-plus-border",
    test(line) {
      for (const cls of line.match(/(["'`])[^"'`]*\1/g) ?? [])
        if (/(^|\s|["'`])border(\s|["'`])/.test(cls) && /\bshadow-(card|raised|btn|overlay)\b/.test(cls))
          return [{ severity: "warn", message: "border + ring shadow", fix: "the shadow tokens already include the hairline ring; drop `border`" }];
      return [];
    },
  },
  {
    id: "as-child",
    test(line) {
      return /\basChild\b/.test(line)
        ? [{ severity: "error", message: "asChild (Radix)", fix: "Base UI composition: render={<Link href=… />} (+ nativeButton={false} on Button)" }]
        : [];
    },
  },
  {
    id: "imports",
    test(line) {
      const m = line.match(/from\s+["'](lucide-react|react-icons[^"']*|@heroicons\/[^"']+|@radix-ui\/[^"']+|radix-ui|vaul|framer-motion|motion\/react)["']/);
      if (!m) return [];
      const icons = /lucide|react-icons|heroicons|react-icons$/.test(m[1]) || m[1] === "@radix-ui/react-icons";
      const motion = /motion/.test(m[1]);
      return [
        {
          severity: "error",
          message: `imports ${m[1]}`,
          fix: icons
            ? "Hugeicons: <HugeiconsIcon icon={XIcon} /> from @hugeicons/react + @hugeicons/core-free-icons"
            : motion
              ? "CSS transitions + Base UI starting/ending styles, or RollingNumber / Reveal / Stagger"
              : "use the Base UI components in components/ui",
        },
      ];
    },
  },
];

/* file-level: loud pills in tables */
function fileRules(file, lines) {
  const out = [];
  const tabular = /<TableCell\b|DataTableColumnDef|cell:\s*\(/.test(lines.join("\n"));
  if (!tabular) return out;
  lines.forEach((line, i) => {
    const variant = line.match(/<Badge\b[^>]*\bvariant=["'](\w+)["']/)?.[1];
    if (/<Badge\b/.test(line) && ["green", "orange", "red", "brand", "destructive"].includes(variant) && !suppressed(lines, i))
      out.push({
        file,
        line: i + 1,
        rule: "table-status",
        severity: "warn",
        message: `<Badge variant="${variant}"> in a table file`,
        fix: "status in tables and lists is <Status tone=…> (a dot + ink text), not a pill",
      });
  });
  return out;
}

function suppressed(lines, i) {
  if (/style-ok/.test(lines[i]) || (i > 0 && /style-ok(?!-start|-end)/.test(lines[i - 1]))) return true;
  for (let j = i - 1; j >= 0; j--) {
    if (/style-ok-end/.test(lines[j])) return false;
    if (/style-ok-start/.test(lines[j])) return true;
  }
  return false;
}

/* ── what to scan ── */
function upstreamBlocks() {
  const dir = path.join(ROOT, "registry/giorgio/meta");
  const skip = new Set();
  for (const name of fs.readdirSync(dir)) {
    const meta = JSON.parse(fs.readFileSync(path.join(dir, name), "utf8"));
    if (meta.source === "beautiful-ui") for (const f of meta.files ?? []) skip.add(path.normalize(f.path));
  }
  return skip;
}

const DEFAULT_PATHS = LIBRARY
  ? ["registry/giorgio/ui", "registry/giorgio/blocks", "registry/giorgio/hooks", "registry/giorgio/examples", "app"]
  : ["app", "components", "lib", "src"];
/* in an app, the library folders are synced copies: check them in the library instead */
const SKIP = LIBRARY
  ? new Set([...upstreamBlocks(), "starter", "app/(docs)"])
  : new Set(["components/ui", "components/blocks", "hooks"]);
const SKIP_DIRS = new Set(["node_modules", ".next", "public", ".context"]);

function* walk(p) {
  const rel = path.relative(ROOT, p);
  if (SKIP.has(rel) || SKIP_DIRS.has(path.basename(p)) || !fs.existsSync(p)) return;
  const stat = fs.statSync(p);
  if (stat.isDirectory()) for (const name of fs.readdirSync(p)) yield* walk(path.join(p, name));
  else if (/\.(tsx|ts|jsx|js|mdx)$/.test(p) && !p.endsWith(".d.ts")) yield p;
}

const args = process.argv.slice(2).filter((a) => !a.startsWith("-"));
const targets = (args.length ? args : DEFAULT_PATHS).map((p) => path.resolve(ROOT, p));

const FIX = process.argv.includes("--fix");
const tokenise = (line) =>
  line.replace(/\b(rounded(?:-[trblse]{1,2})?)-\[(\d+)px\]/g, (m, prefix, px) =>
    RADIUS_TOKENS[px] ? `${prefix}-${RADIUS_TOKENS[px].slice(8)}` : m,
  );

const findings = [];
let fixed = 0;
for (const target of targets)
  for (const file of walk(target)) {
    const rel = path.relative(ROOT, file);
    let lines = fs.readFileSync(file, "utf8").split("\n");
    /* `style-ok-file: why` in the first lines opts a whole file out (e.g. email templates, which need literal colours) */
    if (lines.slice(0, 5).some((line) => /style-ok-file/.test(line))) continue;
    if (FIX) {
      const next = lines.map((line, i) => (suppressed(lines, i) ? line : tokenise(line)));
      const changed = next.filter((line, i) => line !== lines[i]).length;
      if (changed) {
        fs.writeFileSync(file, next.join("\n"));
        fixed += changed;
        lines = next;
      }
    }
    lines.forEach((line, i) => {
      if (suppressed(lines, i)) return;
      for (const rule of RULES) for (const f of rule.test(line)) findings.push({ file: rel, line: i + 1, rule: rule.id, ...f });
    });
    findings.push(...fileRules(rel, lines));
  }

/* ── report ── */
const errors = findings.filter((f) => f.severity === "error");
const warns = findings.filter((f) => f.severity === "warn");
const quiet = process.argv.includes("--errors-only");
for (const f of quiet ? errors : findings) {
  const tag = f.severity === "error" ? "\x1b[31merror\x1b[0m" : "\x1b[33mwarn \x1b[0m";
  console.log(`${f.file}:${f.line}  ${tag}  ${f.message}  \x1b[2m→ ${f.fix}  [${f.rule}]\x1b[0m`);
}
if (FIX) console.log(`fixed ${fixed} line${fixed === 1 ? "" : "s"}`);
console.log(
  `\ncheck-style: ${errors.length} error${errors.length === 1 ? "" : "s"}, ${warns.length} warning${warns.length === 1 ? "" : "s"}` +
    (findings.length ? "  (see STYLE.md → Canonical scale; `// style-ok: why` marks a deliberate exception)" : ""),
);
process.exit(errors.length ? 1 : 0);
