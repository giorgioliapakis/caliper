import * as React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";

import { ReadinessBadge } from "@/components/measure/readiness-badge";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Status } from "@/components/ui/status";
import type { ChannelReadiness } from "@/lib/caliper";
import { CHECK_NAMES, readinessReasons } from "@/lib/channels";
import { channelName, humanizeChannels } from "@/lib/format";

const TONE = { green: "green", amber: "orange", red: "red" } as const;

/* Per-channel readiness: the verdict, the plain-English reason and the
 * cheapest next step, with every check one click away. */
export function ReadinessList({ channels, allChannels }: { channels: ChannelReadiness[]; allChannels: string[] }) {
  const order = { red: 0, amber: 1, green: 2 } as const;
  const sorted = [...channels].sort((a, b) => order[a.status] - order[b.status]);
  const human = (s: string) => humanizeChannels(s, allChannels);

  return (
    <Accordion multiple className="-my-1">
      {sorted.map((c) => {
        const reasons = readinessReasons(c, channelName);
        return (
          <AccordionItem key={c.channel} value={c.channel} data-channel={c.channel}>
            <AccordionTrigger className="py-2.5 hover:bg-transparent">
              <span className="grid min-w-0 flex-1 items-start gap-x-4 gap-y-1 md:grid-cols-[minmax(0,10rem)_9.5rem_minmax(0,1fr)]">
                <span className="truncate">{channelName(c.channel)}</span>
                <ReadinessBadge status={c.status} long className="h-5 text-[12.5px] leading-5 font-normal" />
                <span className="flex min-w-0 flex-col gap-0.5 font-normal">
                  <span className="text-ink-2">{reasons[0] ? human(reasons[0]) : "Enough history, variation and signal to model."}</span>
                  {c.action && (
                    <span className="flex items-start gap-1 text-[12.5px] text-ink-3">
                      <HugeiconsIcon icon={ArrowRight01Icon} size={14} strokeWidth={2} className="mt-0.5 shrink-0" aria-hidden />
                      <span>
                        <span className="text-ink-2">Next:</span> {human(c.action)}
                      </span>
                    </span>
                  )}
                </span>
              </span>
            </AccordionTrigger>
            <AccordionContent>
              <ul className="grid gap-2 pb-1 md:pl-[calc(10rem+1rem)]">
                {c.checks.map((check) => (
                  <li key={check.name} className="grid gap-x-3 gap-y-0.5 text-[12.5px] sm:grid-cols-[11.5rem_minmax(0,1fr)]">
                    <Status tone={check.status === "green" ? "neutral" : TONE[check.status]} className="text-[12.5px] text-ink">
                      {CHECK_NAMES[check.name] ?? check.name}
                    </Status>
                    <span className="text-ink-3">{human(check.explanation)}</span>
                  </li>
                ))}
              </ul>
            </AccordionContent>
          </AccordionItem>
        );
      })}
    </Accordion>
  );
}
