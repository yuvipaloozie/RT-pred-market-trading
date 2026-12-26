import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RT Quant · Paper Trading Ledger",
  description:
    "Compare three independent Kalshi Rotten Tomatoes paper accounts, scan live quotes and review historical research.",
};

const themeInitScript = `
(function() {
  try {
    var saved = localStorage.getItem('rtq-theme');
    var dark = saved ? saved === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
    if (dark) document.documentElement.classList.add('dark');
  } catch (e) {}
})();
`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
