/* Plain-English definitions shown the first time a term appears on a page
 * (brief section 0.9: write for a marketer). Keep each to one or two sentences. */

export const GLOSSARY = {
  interval:
    "90% interval: the range the true value probably sits in. The model is 90% sure it's somewhere inside.",
  roi: "Return on ad spend: revenue each dollar of spend brings in. 2.0× means $2 back for every $1 spent.",
  decisionReady:
    "Decision-ready: solid enough to act on. The model converged (its checks passed) and the whole 90% range sits on one side of break-even, so the decision doesn't hinge on where in it the truth sits. For return, the range is the calibrated one.",
  calibrated:
    "Calibrated interval: the model's own range, widened by how often ranges like it missed the truth in simulated worlds. Decision-ready for return is read from this one; the model's own range is shown beside it.",
  trustGrade:
    "Trust grade (A to D): how well a claim holds up across model variants, simulated worlds, past refits and experiments. A separate question from decision-ready; the trust report sets it.",
  probImprovement:
    "Chance of improvement: the share of plausible outcomes in which this change beats leaving things as they are.",
  downside: "Downside: a bad but plausible outcome. Only 1 in 20 outcomes is worse than this (the 5th percentile).",
  readiness:
    "Readiness: whether the data you have can answer this channel's question. Green: yes. Amber: with caveats. Red: not without new variation or a test.",
  measuredTogether:
    "Measured together: these channels always rise and fall together, so the data can't tell which one drove sales. Their combined effect can still be measured.",
  breakEven: "Break-even: 1.0× returns exactly what was spent. Below it, the channel loses money on this KPI.",
  geoCoverage:
    "Geo coverage: the share of spend placed in a specific region. Regional detail is what lets the model learn from differences between regions.",
  completeThrough:
    "Complete through: the last day of the range your company says is complete and settled in every table (dataset.yaml). The model reads exactly these days.",
  kpiObserved:
    "KPI observed: the share of region-days with a recorded KPI value. A missing day is unknown, not zero sales, so the model skips it rather than learning from it.",
  caps: "Hard caps: limits every proposal must fit inside, whoever made it. Only a workspace admin can change them.",
  holdout:
    "Geo holdout: pause ads in a few regions and compare them with similar regions where nothing changed.",
  evidence: "Evidence: the model runs this proposal is based on. Each run can be replayed exactly.",
} as const;

export type GlossaryKey = keyof typeof GLOSSARY;
