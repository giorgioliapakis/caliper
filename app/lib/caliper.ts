/* Server-side client for the Caliper API (service/src/caliper/api).
 *
 * Every route answers with the standard envelope {ok, data, warnings, errors,
 * next_steps}. Pages call these from Server Components; writes go through the
 * Server Actions in app/(app)/approvals/actions.ts. Nothing here runs in the
 * browser, so neither the API address nor anyone's token reaches the client.
 *
 * Every call carries the signed-in person's own token from their session
 * cookie (lib/session.ts). The API needs a token on every route but
 * /api/health, and access to the workspace for its data (D100). */

import { parseTime } from "@/lib/format";
import { sessionToken } from "@/lib/session";

import type {
  Answer,
  BudgetChange,
  Envelope,
  ExpectedImpact,
  ExperimentSummary,
  ExperimentView,
  LaunchTest,
  Problem,
  ProposalOut,
  ReadinessReport,
  RoiChanges,
  SafetyCaps,
  SpecChange,
  StopTest,
  TestFix,
  TrustReport,
  WhoAmI,
} from "@/lib/caliper-contracts.gen";

export type {
  Actor,
  Answer,
  BudgetChange,
  ChannelBudget,
  ChannelChange,
  ChannelReadiness,
  Check,
  ConfoundedGroup,
  AuditCheck,
  Change,
  ChangeList,
  ExpectedImpact,
  ExperimentSummary,
  ExperimentView,
  Finding,
  LaunchTest,
  Problem,
  ProposalOut,
  ReadinessReport,
  RoiChanges,
  SafetyCaps,
  TestFix,
  TrustCheck,
  TrustClaim,
  TrustReport,
  WhoAmI,
  WorkspaceRole,
} from "@/lib/caliper-contracts.gen";

export const API_URL = (process.env.CALIPER_API_URL ?? "http://127.0.0.1:8700").replace(/\/$/, "");
export const WORKSPACE = process.env.CALIPER_WORKSPACE ?? "default";

/** The one place the auth header is set; every request goes through `call`.
 * `token` defaults to the signed-in person's; sign-in passes the one being checked. */
async function authHeaders(token?: string | null): Promise<Record<string, string>> {
  const bearer = token === undefined ? await sessionToken() : token;
  return bearer ? { authorization: `Bearer ${bearer}` } : {};
}

const TIMEOUT_MS = 5000;

/* ── shapes the API returns that aren't exported contracts (yet) ── */

export type ProposalPayload = BudgetChange | LaunchTest | StopTest | SpecChange | TestFix;

export type Proposal = Omit<ProposalOut, "payload" | "expected_impact"> & {
  payload: ProposalPayload;
  expected_impact: ExpectedImpact | null;
};

/** GET /api/workspaces/{ws}/readiness */
export type Readiness = {
  /** "live" when computed from the loaded data; otherwise a saved report ("demo") */
  source: "live" | "demo" | string;
  computed_at: string | null;
  note: string | null;
  report: ReadinessReport;
};

/** GET /api/workspaces/{ws}/data-health (caliper.queries.data_health): the workspace's newest
 * `caliper data load`. Missing values are null. */
export type DataHealth = {
  workspace_id: string;
  loaded: boolean;
  load: {
    run_id: string;
    snapshot_id: string;
    loaded_at: string | null;
    /** the directory or database it was loaded from */
    origin: string | null;
    /** false when the snapshot isn't in this storage: only the manifest and warnings are known */
    snapshot_available: boolean;
  } | null;
  brand: string | null;
  kpi: { name: string; is_revenue: boolean } | null;
  /** the range the company vouched for as complete (dataset.yaml); the model reads exactly these days */
  complete: { start: string; end: string } | null;
  last_observed_kpi_day: string | null;
  /** share of geo-days in the complete range with an observed KPI, 0–1 */
  kpi_observed_share: number | null;
  geos: number | null;
  channels: {
    channel_id: string;
    /** all spend, including spend in no geo (UNKNOWN) */
    spend: number;
    spend_in_geos: number;
    /** share of spend placed in a geo, 0–1 */
    geo_coverage: number;
    first_spend_day: string | null;
    last_spend_day: string | null;
    /** warning codes the validator raised about this channel when it was loaded (absent on older loads) */
    flags?: string[];
    /** its declared live range in the `channels` table, when declared */
    active_from?: string | null;
    active_to?: string | null;
  }[];
  /** what `caliper data validate` flagged when this data was loaded */
  warnings: { code: string; table?: string | null; count?: number; message: string | null; hint: string | null }[];
};

/** GET /api/workspaces/{ws}/runs */
export type RunSummary = {
  run_id: string;
  kind: string;
  status: string;
  engine: string;
  reason: string | null;
  data_through: string | null;
  converged: boolean | null;
  created_at: string | null;
  finished_at: string | null;
};

/** GET /api/workspaces/{ws}/activity */
export type ActivityEvent = {
  ts: string;
  actor: string;
  action: string;
  target: string | null;
  reason: string | null;
  run_ids: string[];
};

/** GET /api/workspaces/{ws}/settings */
export type WorkspaceSettings = {
  workspace: { id: string; name: string };
  brand: { name: string; geo_unit: string; reporting_currency: string; reporting_timezone: string };
  members: { email: string; role: string }[];
  /** the workspace's safety policy; null means none is set and every write is blocked */
  caps: SafetyCaps | null;
};

/** GET /api/runs/{id} */
export type RunDetail = {
  run_id: string;
  kind: string;
  status: string;
  engine: string;
  reason: string | null;
  created_at: string | null;
  outputs: {
    channel: string | null;
    geo: string | null;
    metric: string;
    estimate: number;
    ci_low: number;
    ci_high: number;
    ci_level: number;
  }[];
};

/* ── results ── */

export type ApiResult<T> =
  | { ok: true; data: T; warnings: Problem[]; nextSteps: string[] }
  | { ok: false; unreachable: boolean; errors: Problem[]; nextSteps: string[] };

const UNREACHABLE: Problem = {
  code: "E_API_UNREACHABLE",
  message: "Can't reach the Caliper API.",
  hint: `Start it with \`uv run caliper serve --port 8700\` (looking for it at ${API_URL}).`,
};

async function call<T>(path: string, init?: RequestInit, token?: string | null): Promise<ApiResult<T>> {
  const auth = await authHeaders(token);
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(TIMEOUT_MS),
      ...init,
      headers: { accept: "application/json", ...init?.headers, ...auth },
    });
  } catch {
    return { ok: false, unreachable: true, errors: [UNREACHABLE], nextSteps: [] };
  }
  let env: Envelope;
  try {
    env = (await res.json()) as Envelope;
  } catch {
    return {
      ok: false,
      unreachable: false,
      errors: [{ code: "E_BAD_RESPONSE", message: `The API answered ${res.status} without an envelope.` }],
      nextSteps: [],
    };
  }
  if (!env.ok) return { ok: false, unreachable: false, errors: env.errors ?? [], nextSteps: env.next_steps ?? [] };
  return { ok: true, data: env.data as T, warnings: env.warnings ?? [], nextSteps: env.next_steps ?? [] };
}

const ws = (path: string) => `/api/workspaces/${encodeURIComponent(WORKSPACE)}${path}`;

/* ── reads ── */

export const getChannelRoi = () => call<Answer[]>(ws("/channels/roi"));

export async function getProposals(status?: string): Promise<ApiResult<Proposal[]>> {
  const res = await call<ProposalOut[]>(ws(`/proposals${status ? `?status=${status}` : ""}`));
  if (!res.ok) return res;
  return { ...res, data: res.data.map(toProposal) };
}

/** The KPI readiness is checked against (the API's default too). */
export const READINESS_KPI = "revenue";
export const getReadiness = () => call<Readiness | null>(ws(`/readiness?kpi=${READINESS_KPI}`));
export const getRoiChanges = () => call<RoiChanges>(ws("/channels/roi/changes"));
export const getDataHealth = () => call<DataHealth>(ws("/data-health"));
/** Who a token belongs to (default: the signed-in person's) and what it can do in each
 * workspace. Fails (401) without a valid token. */
export const getWhoAmI = (token?: string) => call<WhoAmI>("/api/whoami", undefined, token);
export const getRuns = (kind?: string, limit = 10) =>
  call<RunSummary[]>(ws(`/runs?limit=${limit}${kind ? `&kind=${kind}` : ""}`));
export const getActivity = (limit = 20) => call<ActivityEvent[]>(ws(`/activity?limit=${limit}`));
export const getSettings = () => call<WorkspaceSettings>(ws("/settings"));
export const getRun = (id: string) => call<RunDetail>(`/api/runs/${encodeURIComponent(id)}`);
/** The workspace's geo tests, newest first. */
export const getExperiments = () => call<ExperimentSummary[]>(ws("/experiments"));
/** One geo test: design, change list, guard audit and monitoring, readout. */
export const getExperiment = (id: string) => call<ExperimentView>(ws(`/experiments/${encodeURIComponent(id)}`));
/** The newest trust report on the latest fit; null data (with a warning) when none has run. */
export const getTrustReport = () => call<TrustReport | null>(ws("/trust"));
/** One proposal; E_PROPOSAL_NOT_FOUND if it's in a workspace this person can't use. */
export async function getProposal(id: string): Promise<ApiResult<Proposal>> {
  const res = await call<ProposalOut>(`/api/proposals/${encodeURIComponent(id)}`);
  return res.ok ? { ...res, data: toProposal(res.data) } : res;
}

/* ── writes (called from Server Actions only) ── */

export function decide(proposalId: string, verb: "approve" | "reject", note: string, token: string) {
  const query = note ? `?note=${encodeURIComponent(note)}` : "";
  return call<ProposalOut>(
    `/api/proposals/${encodeURIComponent(proposalId)}/${verb}${query}`,
    { method: "POST" },
    token,
  );
}

/* ── helpers ── */

function toProposal(p: ProposalOut): Proposal {
  const impact = p.expected_impact as Partial<ExpectedImpact>;
  return {
    ...p,
    payload: p.payload as unknown as ProposalPayload,
    expected_impact: typeof impact?.kpi_delta === "number" ? (impact as ExpectedImpact) : null,
  };
}

/** A pending proposal past its expiry is expired, even before the API marks it. */
export function effectiveStatus(p: Pick<Proposal, "status" | "expires_at">, now = Date.now()) {
  if (p.status === "pending" && p.expires_at && parseTime(p.expires_at) < now) return "expired";
  return p.status;
}
