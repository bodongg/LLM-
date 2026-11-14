import type { NextConfig } from "next";

const hostedOnVercel = process.env.VERCEL === "1";
const configuredModelApi = process.env.MODEL_API_URL?.trim();
const modelApi = (configuredModelApi || (hostedOnVercel ? "" : "http://127.0.0.1:8000")).replace(/\/+$/, "");

const config: NextConfig = {
  devIndicators: false,
  agentRules: false,
  env: {
    NEXT_PUBLIC_MODEL_BACKEND_CONFIGURED: String(Boolean(modelApi || process.env.NEXT_PUBLIC_API_URL?.trim())),
  },
  async rewrites() {
    if (!modelApi) return [];
    return ["health", "sources", "analyze"].map((endpoint) => ({
      source: `/api/model/${endpoint}`,
      destination: `${modelApi}/${endpoint}`,
    }));
  },
};

export default config;
