---
description: Review changed UI for consistency with the Caliper UI system
argument-hint: [files or route]
---

Review ${ARGUMENTS:-the UI changed on this branch (git diff)} against the Caliper UI system.

1. Run `node scripts/check-style.mjs` on the changed files; list every error and warning with a fix.
2. Read the changed components and check them against `STYLE.md` ("Taste", "Delight budget", "Canonical scale") and
   the recipes in `AGENTS.md`:
   - hand-rolled versions of things in `components/ui` / `components/blocks` (headers, stat cards, tables, menus,
     selects, reveals, rolling numbers)
   - more than one primary button per view; colour used for anything but status, deltas, focus or the one CTA
   - motion that doesn't answer a user action, more than one crafted moment per surface, bounce/overshoot
   - missing loading / empty / error states; missing dark-mode or 390px considerations
   - placeholder text that isn't believable content
3. If the app is running, screenshot the affected routes in light and dark at desktop and 390px and compare them
   with an existing page.
4. Report findings ranked by how much they'd make the product feel inconsistent, each with the exact change to make.
   Don't edit files unless asked.
