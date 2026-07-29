export const metadata = { title: "Agentic RAG Assistant" };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, fontFamily: "system-ui, sans-serif", background: "#0e1117", color: "#e6e6e6" }}>
        {children}
      </body>
    </html>
  );
}
