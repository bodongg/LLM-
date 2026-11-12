import type { NextConfig } from "next";

const modelApi = (process.env.MODEL_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const config: NextConfig = {
  devIndicators: false,
  agentRules: false,
  async rewrites() {
    return ["health", "sources", "analyze"].map((endpoint) => ({
      source: `/api/model/${endpoint}`,
      destination: `${modelApi}/${endpoint}`,
    }));
  },
};

export default config;
