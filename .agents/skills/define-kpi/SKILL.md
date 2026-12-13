---
name: define-kpi
description: Decide what the model should optimise (revenue, orders, signups, installs) and what one unit is worth. Use during setup or when a brand changes how it measures success.
---

# Define the KPI

1. Ask what the business is trying to grow, and where that number is recorded (Shopify, Stripe, GA4, app store, CRM, warehouse table).
2. Prefer the number closest to money that is recorded reliably and daily by region.
3. If the KPI isn't revenue, ask what one unit is worth and on what basis: average revenue, margin, or lifetime value. Record the basis; ROI means different things on each.
4. Check that platform-reported conversions are **not** used as the KPI. They're the platforms' own attribution, which is what we're trying to check.
5. Record it in `context/intake.yaml` under `kpis` (name, is_revenue, value_per_unit, value_basis, source).
