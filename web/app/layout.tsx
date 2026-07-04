import type { Metadata } from "next";
import { SpeedInsights } from "@vercel/speed-insights/next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CatBCS — Cat Body Condition Score from a photo",
  description:
    "CatBCS estimates a 9-point body-condition score for a cat from a single photo, with an uncertainty-based reject option. Research/triage aid — not veterinary advice.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        {children}
        <SpeedInsights />
      </body>
    </html>
  );
}
