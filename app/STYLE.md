# Caliper UI — component authoring guide

Stack: Next 16, Tailwind v4, shadcn registry, pnpm.
Caliper UI is a shadcn-compatible library that extends **Beautiful UI's** design language (cloned from
beautifului.dev, MIT). The ported upstream pieces are the style reference, so read some before writing:
- `components/ui/button.tsx` (canonical shadcn-shaped file: cva, data-slot, Base UI Button with `render`)
- `components/ui/glide-menu.tsx` (signature gliding hover highlight)
- `components/blocks/approval-card.tsx` (checkbox/radio look, footer, motion)
- `components/blocks/search.tsx`, `prompt-bar.tsx` (menus/popovers look), `filter-table.tsx` (chips, table, status tags)
- `app/styles/foundation.css` (all tokens, utilities, keyframes)

## Files you create per component `<name>` (kebab-case, same name as shadcn's)
1. `components/ui/<name>.tsx`: the component.
2. `registry/giorgio/meta/<name>.json`:
   `{ "name": "<name>", "type": "registry:ui", "title": "Title Case", "description": "One crisp sentence.", "category": "<cat>", "files": [{ "path": "components/ui/<name>.tsx" }] }`
   Categories: actions, forms, overlays, navigation, data-display, feedback, layout, motion, ai, data.
3. `registry/giorgio/examples/<name>-demo.tsx`: default-exported demo shown in the docs preview (on a striped
   backdrop, centered). Make it realistic and a bit delightful. Reuse upstream's narrative (an ice-cream business,
   "Creamery Ops": flavors, suppliers like Cone King / Kumo Creamery, restocks, churn batches). You may add
   more examples as `<name>-<variant>-demo.tsx` and import them into the main demo if you want several states.
Dependencies are auto-detected from imports by `scripts/build-registry.mjs`. Just import things.
Installed packages you may use: @base-ui/react (see the Base UI section),
cmdk, sonner, vaul, react-day-picker (v10), date-fns, input-otp, react-resizable-panels (v4), embla-carousel-react,
next-themes, class-variance-authority, @hugeicons/react + @hugeicons/core-free-icons.

## shadcn compatibility (non-negotiable)
- Same file name, same exported component names, same props and parts as shadcn's current Base UI (base-nova) version,
  so shadcn-authored code drops in. Keep `data-slot="..."` attributes, `className` merged via `cn` from `@/lib/utils`,
  function components with `React.ComponentProps<...>` (no forwardRef). Reference source:
  `curl -s https://ui.shadcn.com/r/styles/base-nova/<name>.json` (the files[0].content). Copy the API/behaviour;
  **restyle** everything in the Beautiful UI language below. Extra variants/props are welcome as additions.
- Import siblings as `@/components/ui/<other>` (e.g. use our Button via `buttonVariants`). Never `@/components/...`.
- Icons: Hugeicons only: `import { HugeiconsIcon } from "@hugeicons/react"; import { Tick02Icon } from "@hugeicons/core-free-icons";`
  `<HugeiconsIcon icon={Tick02Icon} size={14} strokeWidth={2} />`. Common: Tick02Icon, ArrowDown01Icon, ArrowRight01Icon,
  ArrowLeft01Icon, ArrowUp01Icon, Cancel01Icon, Search01Icon, MoreHorizontalIcon, CircleIcon, MinusSignIcon, Add01Icon.
  Verify names exist: `grep -c "\bNameIcon\b" node_modules/@hugeicons/core-free-icons/dist/types/index.d.ts`.
- Add `"use client"` when the file uses hooks/Base UI/context.

## Base UI (the primitive layer)
Components are built on **Base UI** (`@base-ui/react`, v1.8). Don't use Radix.
- API reference = shadcn's Base UI style: `curl -s https://ui.shadcn.com/r/styles/base-nova/<name>.json` (files[0].content).
  Match its exported names, props, parts and third-party choices (e.g. command keeps cmdk, sonner keeps sonner,
  input-otp keeps input-otp, drawer uses `@base-ui/react/drawer`, hover-card uses `@base-ui/react/preview-card`).
  Keep OUR styling, motion and extras (gliding highlights, sliding indicators, variants); only the primitive layer changes.
- Base UI docs as markdown: `curl -s https://base-ui.com/llms.txt` lists pages, e.g.
  `https://base-ui.com/react/components/menu.md`, `.../handbook/composition.md`, `.../handbook/animation.md`.
- Imports: `import { Dialog as DialogPrimitive } from "@base-ui/react/dialog";` Props types: `DialogPrimitive.Popup.Props`.
- Composition: `render` replaces `asChild`. `<DialogTrigger render={<Button variant="secondary" />}>Open</DialogTrigger>`.
  Our Button is Base UI's Button: to render a link use `<Button render={<Link href="/x" />} nativeButton={false}>`.
  Triggers that render a non-button element also need `nativeButton={false}`.
- Floating parts use Portal > Positioner (side/align/sideOffset live here) > Popup. Transform origin is
  `origin-(--transform-origin)`. Available size vars: `--available-height`, `--anchor-width`, etc.
- State attributes (these differ from Radix): `data-open` / `data-closed` (not data-[state=open]), `data-checked` / `data-unchecked`,
  `data-highlighted`, `data-disabled`, `data-pressed`, `data-selected`, `data-popup-open` (on triggers whose popup is open),
  `data-side`, `data-orientation`, `data-starting-style` / `data-ending-style` (enter/exit transitions; preferred over
  keyframes: e.g. `transition-[opacity,scale] data-starting-style:opacity-0 data-starting-style:scale-95 data-ending-style:opacity-0`).
  Tailwind v4: `data-open:` works as a variant for boolean data attributes.
- Accordion/Collapsible panels expose `--accordion-panel-height` / `--collapsible-panel-height` for height transitions.
- Tabs has a built-in `Tabs.Indicator` exposing `--active-tab-left/width/top/height`: great for our sliding thumb.

## The Beautiful UI language (restyle to this)
Use the **palette classes** inside components: `bg-page bg-canvas bg-surface bg-inset bg-field bg-hover bg-hover-2`,
`text-ink text-ink-2 text-ink-3`, `border-line border-line-strong`, `bg-brand text-brand-ink bg-brand-tint`,
`green/orange/red` + `-tint`, `bg-tooltip text-tooltip-foreground`. Shadows: `shadow-hairline shadow-btn shadow-card
shadow-raised shadow-overlay shadow-inset-field` (rings are baked into these, so don't add a border too). Radii:
`rounded-chip`(6) `rounded-control`(8) `rounded-card`(10) `rounded-window`(14) `rounded-full`. Easing:
`ease-out-strong`, `ease-in-out-strong`. Animations: `animate-fade-in`, `animate-fade-up`, `animate-pop-in`.
tw-animate-css is also loaded (`data-open:animate-in fade-in-0 zoom-in-95` etc. work).

- **Type**: small and precise. Body/control text `text-[13px]`, meta `text-[12px]`/`text-[12.5px]`, tiny labels
  `text-[11px]`/`text-[11.5px]`, titles `text-[14px] font-medium`, dialog titles `text-[15px] font-semibold tracking-[-0.01em]`.
  `tabular-nums` for numbers. Weights: 400/500, 600 only for big titles.
- **Color is a condiment**: monochrome ink by default. Selected/checked/on = `bg-ink text-canvas` (not blue).
  Brand blue for focus rings, links, the one primary CTA when needed, and selection highlights.
- **Surfaces**: cards `rounded-card bg-surface shadow-card`; floating (menus, popovers, selects) `rounded-card bg-surface p-1 shadow-raised`
  for small menus, `rounded-window bg-surface shadow-overlay` for dialogs/sheets/large panels. Paddings come from the
  `primitive-card-pad` (12px), `primitive-card-bar` (10px 12px), `primitive-card-footer` (10px) utilities.
- **Rows in menus/lists**: `h-8 rounded-chip px-2 text-[13px] text-ink`, highlight `bg-hover` (`data-highlighted:bg-hover`),
  secondary text `text-ink-3 text-[12px]`, separators `h-px bg-line -mx-1 my-1`, group labels `px-2 py-1 text-[11px] font-medium text-ink-3`,
  shortcuts `text-[11px] text-ink-3 tracking-wide`, check indicators with Tick02Icon at 13-14px in ink.
  Lists with a persistent selected fill (navs, sidebars): the active row is raised (`bg-surface shadow-btn`), hover
  is the flat gliding fill, and rows sit `gap-1` apart, so the two pills never touch.
  Where feasible, use the **GlideMenu** idea (one highlight layer that glides between rows, 220ms ease-out-strong) for
  hover highlights. It's the library's signature. Keyboard highlight must still work.
- **Fields**: controls are 32px (`h-8`), `rounded-control`, `bg-surface shadow-btn` (hairline ring + micro shadow),
  `px-2.5 text-[13px] placeholder:text-ink-3`. Focus: `focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]` (no outline).
  Invalid: `aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]` plus a red message; labels stay ink. Disabled `opacity-50`. A "soft" alternative
  surface is `bg-field` + `border border-line` → focus `border-line-strong` (used by the chat composer).
- **Checkbox/radio** (from ApprovalCard): `size-4`, radio `rounded-full`, checkbox `rounded-[5px]`; off =
  `shadow-[inset_0_0_0_1.5px_var(--line-strong)]`; on = `bg-ink text-canvas`; radio dot `size-1.5 bg-canvas` scaling in.
- **Buttons**: use `buttonVariants` from `@/components/ui/button` (variants: primary, secondary, ghost, brand, success,
  quiet, default, destructive, outline, link; sizes: xs, sm, md, lg, default, icon, icon-xs, icon-sm, icon-lg). Pills by default.
- **Motion**: fast and strong. 100–150ms color transitions, 180–380ms entrances with `ease-out-strong`, `active:scale-[0.96]`
  on pressables, enter = pop-in (scale .95→1 + fade) from the trigger's transform-origin (`origin-(--transform-origin)`),
  exit a touch faster. Height/reveal via `grid-template-rows 0fr→1fr`. Respect reduced motion (the foundation already clamps durations).
  Details that make it feel crafted: sliding indicators (tabs, segmented toggles), rolling numbers, gliding highlights.
- **Status in tables and lists** uses `Status` (neutral text + colored dot), never tinted pills. Color only the
  states that need attention; "normal" states get a neutral dot. Deltas are colored text, not badges.
- **Dark mode** is automatic via tokens. Never hardcode colors except as `--tag-base` hues or chart colors.
  For colored pills use `.status-tag` + `style={{ "--tag-base": "oklch(...)" }}`, or the tint tokens.
- Accessibility: keep Base UI semantics, visible focus (`focus-visible:` brand ring), aria labels on icon buttons, hover states
  that don't stick on touch.
- **Canonical scale** (measured live across the library; match it, don't invent new values):
  | | value |
  |---|---|
  | Controls (button md, input, select, combobox, input-group) | 32px (`h-8`); `sm` 28px; `xs` 24–28px |
  | Rows in popups (menu, select, combobox, command, menubar) | 32px, `rounded-chip`, `px-2`, 13px |
  | Nav rows on the page (sidebar) | 32px, `rounded-control`, `gap-1`; docs/glide rows 28px `rounded-chip` |
  | Popup shell | `rounded-card p-1 shadow-raised`. Nested radius rule: inner = outer − inset (10 − 4 = 6) |
  | Table cells | `px-3`; checkbox column `w-10 pl-3 pr-0`, checkbox block-level (not baseline-aligned) |
  | Radii | only tokens in `ui/`: chip 6 · control 8 · card 10 · window 14 · full. Checkbox 5 and nested buttons 5 are the only extras |
  | Glides (GlideMenu, menus, select, sidebar, tabs, toggle-group) | 220ms `ease-out-strong`; highlight fade 150ms |
  | Popups (menu, select, combobox, popover, hover-card) | open 180ms / close 120ms, scale .95 + 4px nudge |
  | Tooltip | 120ms / 100ms, scale .96 + 2px |
  | Overlays | dialog / alert-dialog 250ms · sheet 380ms · drawer 450ms · sidebar rail 280ms `ease-link` |
  | Color/hover transitions | 100–150ms |
  | Focus | fields: brand halo shadow; buttons/controls: `outline-2 outline-brand outline-offset-2` |
  Upstream Beautiful UI blocks keep their original literal values (fidelity with upstream); new work uses the tokens.

### Enforced by `pnpm lint`
`scripts/check-style.mjs` runs after eslint (here and in every app made from the starter) and fails on drift:
radii that should be tokens (`--fix` rewrites them), raw palette or hex colours in classes, `asChild`, Radix /
lucide / framer-motion imports, bounce and overshooting easing. It warns on off-scale type, durations and radii,
`font-bold`, `bg-white`/`text-black`, a `border` on top of a ring shadow, and coloured Badges in table files.
Small nested radii (2–7px: swatches 4, checkbox/kbd/buttons inside fields 5, logo tiles 7) are allowed.
A deliberate exception gets a reason: `// style-ok: why` on or above the line, or
`/* style-ok-start: why */ … /* style-ok-end */` around a block, or `/* style-ok-file: why */` in a file's first
lines for files that can't use tokens at all (email templates need literal colours). Data colours (swatches, chart series) belong in
`style={{}}`, not in class names.

## Taste (what makes it feel like Beautiful UI)
The library's character is **quiet precision with a few crafted moments**. Read this before adding anything visual.

- **Monochrome first.** Ink on warm-neutral surfaces. Colour is a signal (a status dot, a delta, the one brand CTA,
  focus), never decoration. If a screen looks colourful, something is wrong.
- **Small, dense, exact type.** 13px body, 12–12.5px meta, 11–11.5px labels, `tabular-nums` on every number,
  `tracking-[-0.01em]` only on titles. Numbers align; truncation is deliberate (`truncate`, never wrapping chips).
- **Depth from light, not lines.** Smooth multi-layer shadows with a baked-in hairline ring (`shadow-card`,
  `shadow-raised`) instead of borders. Selected things rise (`bg-surface shadow-btn`); hover is a flat tint.
- **Nested geometry.** Inner radius = outer radius − inset. Pills for actions, 8px for fields, 10px for cards.
- **Real content.** Demos tell a story (Creamery Ops: flavors, suppliers, churn batches) with believable numbers,
  names and timestamps. Never lorem ipsum, never "Item 1".

### Delight budget (motion that earns its place)
- **Motion answers the user.** Press, hover, open, change, complete. Nothing moves on its own except genuinely
  live state (a pulsing status dot, a streaming caret, a shimmer while something is loading).
- **One moment per surface.** A card may have one crafted beat (a number rolling, rows resolving one per beat,
  a highlight gliding). High-frequency actions (typing, row hover, tab switching) get fast, plain feedback.
- **Fast and strong.** Feedback ≤ 150ms, entrances 180–380ms on `ease-out-strong`, exits quicker than entrances.
  No bounce, no overshoot, no spin-for-fun, no confetti. Scale tweens stay subtle (0.95–1, press 0.96).
- **Motion carries meaning.** Glides show *where* you are, enter-from-trigger shows *what* opened it, a rolling
  number shows *that* it changed, a stagger (≈80–110ms per item) shows *order*. If it has no meaning, cut it.
- **Continuity over replacement.** Morph what's there (height via `grid-template-rows 0fr→1fr`, indicator slides,
  cross-fades) rather than unmounting and popping new content in.
- **Always interruptible and always optional.** Use CSS transitions / Base UI starting-ending styles (they reverse
  mid-flight), and honour `prefers-reduced-motion` (the foundation clamps durations; JS choreography must check it).

## Verify before you finish (all must pass)
1. `node scripts/build-registry.mjs` (validates meta + imports, regenerates the docs index)
2. `npx tsc --noEmit`
3. `pnpm lint` (eslint + `scripts/check-style.mjs`, 0 errors)
4. Look at it: `pnpm dev`, open `/components/<name>` and `/gallery`, and check light and dark plus the interactive
   states (open menus, focus rings, disabled, invalid).
