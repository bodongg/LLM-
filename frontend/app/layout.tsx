import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "LLM Visualizer",
  description: "Follow a real language model, one token at a time.",
  other: { "page-type": "software", "site-kind": "software" },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" data-type="software">
      <body>{children}</body>
    </html>
  );
}
