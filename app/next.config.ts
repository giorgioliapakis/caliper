import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false,
  // Don't let `next dev` append generated rules to AGENTS.md; ours is curated.
  agentRules: false,
  // `next dev` only trusts localhost; without this, opening the app at 127.0.0.1 blocks
  // its scripts (nothing hydrates, so buttons do nothing). Dev only; hostnames, no ports.
  allowedDevOrigins: ["127.0.0.1"],
};

export default nextConfig;
