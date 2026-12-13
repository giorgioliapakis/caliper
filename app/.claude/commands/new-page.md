---
description: Build a new page that matches the Caliper UI system
argument-hint: <what the page is for>
---

Build a new page for: $ARGUMENTS

1. Read `AGENTS.md` and the "Taste", "Delight budget" and "Canonical scale" sections of `STYLE.md`.
2. Pick the closest recipe from the table in `AGENTS.md` (list, detail, create/edit, settings, dashboard…) and open
   that file. Build by copying its structure; compose from `components/ui` and `components/blocks`, don't hand-roll
   anything that exists there.
3. Add the route under `app/(app)/`, and one line to `lib/site.ts` if it belongs in the nav.
4. Use believable placeholder data (in `lib/`), never lorem ipsum. Colour only for status and deltas; at most one
   crafted moment on the page.
5. Add loading / empty / error states if the page will fetch.
6. Run `pnpm typecheck` and `pnpm lint` (includes the style check) and fix everything they report.
7. Run the app and look at the page in light and dark, at desktop width and at 390px. Compare it with an existing
   page side by side; spacing, header, type sizes and controls should be indistinguishable in style.
8. Work through the "Before calling a page done" list in `AGENTS.md` and report anything you deliberately left out.
