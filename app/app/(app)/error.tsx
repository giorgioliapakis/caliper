"use client";

import { StatusPage } from "@/components/blocks/status-page";
import { Button } from "@/components/ui/button";

export default function AppError({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <StatusPage variant="error" meta={error.digest ? `Ref ${error.digest}` : undefined} className="min-h-full">
      <Button variant="primary" onClick={reset}>
        Try again
      </Button>
    </StatusPage>
  );
}
