import Link from "next/link";

import { StatusPage } from "@/components/blocks/status-page";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <StatusPage variant="not-found">
      <Button variant="primary" render={<Link href="/" />} nativeButton={false}>
        Back to overview
      </Button>
    </StatusPage>
  );
}
