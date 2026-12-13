# Agent guide

This app uses **Caliper UI** (shadcn-compatible, Base UI primitives, Beautiful UI's design language).
Read `STYLE.md` before building UI; "Taste", "Delight budget" and "Canonical scale" are the bar.

## Start from a recipe, not a blank file
Copy the closest working example and adapt it. Every page in the app is one of these:

| Building… | Copy | Pieces |
|---|---|---|
| A page | any `app/(app)/*/page.tsx` | `PageHeader` (+ `PageHeaderActions`, `PageHeaderTabs`) in `mx-auto max-w-[1200px] px-4 py-6 sm:px-8 sm:py-8 gap-6` |
| Dashboard | `components/dashboard.tsx` | `StatGrid`/`StatCard`, `Card` + `Chart`, range `ToggleGroup` in the header |
| List / table | `components/customers-table.tsx` | `DataTable` block: faceted filters, row actions, bulk bar, `Status` dots |
| Detail | `components/customer-sheet.tsx` | `Sheet` opened by row click: id + `Status` chip, `dl` rows, one primary action |
| Create / edit | `components/new-customer-dialog.tsx` | `Dialog` + `Form` (react-hook-form + zod), `<Button loading>` while submitting, toast on success |
| Settings | `components/settings-forms.tsx` | `SettingsSection`/`SettingsCard`/`SettingsRow`, `SettingsSaveFooter` (Save/Discard only while dirty) |
| Auth | `components/caliper/sign-in-form.tsx` | `AuthCardShell` parts + a server action (`app/session-actions.ts`); see README "Signing in" |
| Empty / error / 404 / loading | `app/not-found.tsx`, `app/(app)/error.tsx`, `app/(app)/loading.tsx` | `StatusPage`, `Empty`, `Skeleton` |

New nav destination: add one line to `lib/site.ts` (sidebar, breadcrumb and ⌘K read from it).

## Rules that matter most
- Compose from `components/ui` and `components/blocks`; don't hand-roll a pattern that exists (menus, selects,
  tables, headers, stat cards, reveals, rolling numbers).
- Colour is a signal: ink by default; status is a `Status` dot; deltas are coloured text; one primary button per view.
- Motion answers the user, one crafted moment per surface, no bounce. Use `RollingNumber`, `Reveal`, `Stagger`.
- Base UI composition uses `render`, not `asChild`: `<Button render={<Link href="/x" />} nativeButton={false}>`.
- Icons are Hugeicons: `<HugeiconsIcon icon={Search01Icon} size={16} strokeWidth={1.8} />`.
- Real content in placeholders (names, numbers, dates), never lorem ipsum.
- Don't edit `components/ui`, `components/blocks`, `hooks`, `lib/utils.ts`, `app/styles` or `scripts/check-style.mjs`:
  they're synced from the library and will be overwritten. Wrap or compose instead.
- Next.js 16: read `node_modules/next/dist/docs/` before using APIs you're unsure of.

## Before calling a page done
1. It's built from a recipe above and uses `PageHeader`.
2. No new colours, radii, font sizes or durations (`pnpm lint` runs the style check; fix errors, read warnings).
3. At most one crafted moment; everything else is plain and fast.
4. Empty, loading and error states exist for anything that fetches.
5. Looked at in light **and** dark, at desktop **and** 390px wide.
6. `pnpm typecheck`, `pnpm lint`, `pnpm build` pass.
