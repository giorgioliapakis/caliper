"use client";

import { useId, useState, useTransition } from "react";
import { useRouter } from "next/navigation";
import { toast } from "sonner";

import { decideProposal } from "@/app/(app)/approvals/actions";
import { Button } from "@/components/ui/button";
import { GlideMenu } from "@/components/ui/glide-menu";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

/* The decision for one pending proposal, in ApprovalCard's look (components/blocks/approval-card):
 * step 1 picks Approve or Reject, step 2 takes the note for the audit log (pick reasons,
 * write your own, or both). It's Caliper's own because the note needs several lines and the
 * block's free-text answer is a one-line input.
 *
 * One verb all the way through: the choice says "Approve", the button that records it says
 * "Approve", and the result says "Approved" (the same for Reject). */

const NOTES = {
  approve: ["Evidence and caps check out", "Small enough to learn from", "Fits this quarter's plan"],
  reject: ["Range is too wide to act on", "Wait for the next model run", "Clashes with a planned promotion"],
} as const;

const VERB = {
  approve: { label: "Approve", done: "Approved", ask: "Add a note for the audit log" },
  reject: { label: "Reject", done: "Rejected", ask: "Why reject it? This goes in the audit log." },
} as const;

type Verb = keyof typeof NOTES;

/** The note sent with the decision: picked reasons first, then what the person wrote. */
function decisionNote(verb: Verb, picked: string[], written: string): string {
  const allowed: readonly string[] = NOTES[verb];
  return [...allowed.filter((n) => picked.includes(n)), written.trim()].filter(Boolean).join(". ");
}

function Choice({ on, kind, label, onClick }: { on: boolean; kind: "radio" | "check"; label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      data-menu-row
      aria-pressed={on}
      onClick={onClick}
      className="relative z-10 flex items-center gap-1.5 rounded-control py-1 pr-2 pl-1 text-left transition-colors duration-100"
    >
      <span
        className={cn(
          "flex size-4 shrink-0 items-center justify-center transition-colors duration-200",
          kind === "radio" ? "rounded-full" : "rounded-[5px]",
          on ? "bg-ink text-canvas" : "text-transparent shadow-[inset_0_0_0_1.5px_var(--line-strong)]",
        )}
      >
        {kind === "radio" ? (
          <span className={cn("size-1.5 rounded-full bg-canvas transition-transform duration-200", on ? "scale-100" : "scale-0")} />
        ) : (
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M20 6L9 17l-5-5" />
          </svg>
        )}
      </span>
      <span className={cn("text-[13px] leading-none transition-colors duration-200", on ? "text-ink" : "text-ink-2")}>{label}</span>
    </button>
  );
}

export function DecisionPanel({ id, title }: { id: string; title: string }) {
  const router = useRouter();
  const noteId = useId();
  const [verb, setVerb] = useState<Verb | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [written, setWritten] = useState("");
  const [done, setDone] = useState(false);
  const [pending, startTransition] = useTransition();

  const note = verb ? decisionNote(verb, picked, written) : "";

  const choose = (next: Verb) => {
    if (next !== verb) setPicked([]);
    setVerb(next);
  };

  const submit = () => {
    if (!verb || !note || pending) return;
    const decision = verb;
    setDone(true);
    startTransition(async () => {
      const res = await decideProposal(id, decision, note);
      if (res.ok) {
        toast.success(VERB[decision].done, {
          description: decision === "approve" ? "It's ready to apply." : "The agent will see your note.",
        });
        router.refresh();
      } else {
        toast.error(res.message, { description: res.hint ?? undefined });
        setDone(false);
        setVerb(null);
        setPicked([]);
        setWritten("");
      }
    });
  };

  if (done && verb) {
    return (
      <div data-slot="decision-panel" aria-busy={pending} className="flex w-full max-w-80 animate-pop-in items-center gap-3">
        <span
          className={cn(
            "inline-flex items-center gap-1.5 rounded-full py-1 pr-2.5 pl-1 text-[12.5px] font-medium",
            verb === "approve" ? "bg-green-tint text-green" : "bg-inset text-ink-2",
          )}
        >
          <span
            className={cn(
              "flex size-4.5 items-center justify-center rounded-full text-canvas",
              verb === "approve" ? "bg-green" : "bg-ink-2",
            )}
          >
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M20 6L9 17l-5-5" />
            </svg>
          </span>
          {pending ? "Sending…" : VERB[verb].done}
        </span>
      </div>
    );
  }

  return (
    <div data-slot="decision-panel" data-step={verb ? "note" : "choose"} className="w-full max-w-80">
      <div className="overflow-hidden rounded-card bg-surface shadow-card">
        {verb === null ? (
          <div key="choose" className="primitive-card-pad animate-fade-in">
            <div className="text-[14px] font-medium text-ink">{title}?</div>
            <GlideMenu className="mt-2.5 flex flex-col gap-1" highlightClassName="inset-x-0 rounded-control bg-hover">
              <Choice kind="radio" on={false} label={VERB.approve.label} onClick={() => choose("approve")} />
              <Choice kind="radio" on={false} label={VERB.reject.label} onClick={() => choose("reject")} />
            </GlideMenu>
          </div>
        ) : (
          <div key="note" className="primitive-card-pad animate-fade-in">
            <div className="text-[14px] font-medium text-ink">{VERB[verb].ask}</div>
            <GlideMenu className="mt-2.5 flex flex-col gap-1" highlightClassName="inset-x-0 rounded-control bg-hover">
              {NOTES[verb].map((reason) => (
                <Choice
                  key={reason}
                  kind="check"
                  on={picked.includes(reason)}
                  label={reason}
                  onClick={() =>
                    setPicked((current) => (current.includes(reason) ? current.filter((n) => n !== reason) : [...current, reason]))
                  }
                />
              ))}
            </GlideMenu>
            <label htmlFor={noteId} className="sr-only">
              Your note
            </label>
            <Textarea
              id={noteId}
              value={written}
              rows={3}
              maxLength={2000}
              placeholder="Write your own note…"
              onChange={(event) => setWritten(event.target.value)}
              onKeyDown={(event) => {
                // Enter starts a new line; ⌘/Ctrl+Enter records the decision.
                if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
                  event.preventDefault();
                  submit();
                }
              }}
              className="mt-2 max-h-48 resize-none"
            />
          </div>
        )}

        <div className="primitive-card-footer flex items-center justify-between gap-3">
          <span className="pl-1 text-[12px] font-medium text-ink-3 tabular-nums">{verb ? "2 / 2" : "1 / 2"}</span>
          {verb ? (
            <div className="-mr-0.5 flex items-center gap-1.5">
              <Button variant="ghost" size="sm" onClick={() => setVerb(null)}>
                Back
              </Button>
              <Button variant="brand" size="sm" disabled={!note} onClick={submit}>
                {VERB[verb].label}
              </Button>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
