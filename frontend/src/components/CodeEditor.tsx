import Editor, { loader, type OnMount } from "@monaco-editor/react";
import * as monaco from "monaco-editor/editor/editor.api";
import "monaco-editor/languages/definitions/python/register";
import EditorWorker from "monaco-editor/editor/editor.worker?worker";
import { useEffect, useRef } from "react";

import type { Finding } from "../api";

// Bundle Monaco with the app (editor core + Python only) instead of loading it from a CDN,
// so the editor works offline and no third-party script is fetched at runtime.
self.MonacoEnvironment = { getWorker: () => new EditorWorker() };
loader.config({ monaco });

import { useTheme } from "../theme";

// Editor themes matched to tokens.css. Monaco paints its own canvas and cannot read CSS
// variables, so the few colours it needs are repeated here (hex, as its API requires).
monaco.editor.defineTheme("h0-midnight", {
  base: "vs-dark",
  inherit: true,
  rules: [
    { token: "comment", foreground: "64748B", fontStyle: "italic" },
    { token: "keyword", foreground: "A78BFA" },
    { token: "string", foreground: "67E8F9" },
    { token: "number", foreground: "FBBF24" },
  ],
  colors: {
    "editor.background": "#0A101C",
    "editor.foreground": "#CBD5E1",
    "editorLineNumber.foreground": "#475569",
    "editorLineNumber.activeForeground": "#94A3B8",
    "editor.lineHighlightBackground": "#131B2E",
    "editor.selectionBackground": "#22D3EE33",
    "editorCursor.foreground": "#22D3EE",
    "editorIndentGuide.background1": "#1E293B",
    "editorGutter.background": "#0A101C",
  },
});
monaco.editor.defineTheme("h0-paper", {
  base: "vs",
  inherit: true,
  rules: [{ token: "comment", foreground: "64748B", fontStyle: "italic" }],
  colors: {
    "editor.background": "#FFFFFF",
    "editor.lineHighlightBackground": "#F1F5F9",
    "editorCursor.foreground": "#0891B2",
    "editor.selectionBackground": "#0891B226",
  },
});

export function CodeEditor({
  value, onChange, findings, focusLine, height = "420px",
}: {
  value: string;
  onChange: (v: string) => void;
  findings: Finding[];
  focusLine: number | null;
  height?: string;
}) {
  const editorRef = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const decorations = useRef<monaco.editor.IEditorDecorationsCollection | null>(null);
  const theme = useTheme();

  const onMount: OnMount = (editor) => {
    editorRef.current = editor as unknown as monaco.editor.IStandaloneCodeEditor;
    decorations.current = editorRef.current.createDecorationsCollection([]);
  };

  // Highlight every line that has a finding; the hover shows what was found.
  useEffect(() => {
    const editor = editorRef.current;
    if (!editor || !decorations.current) return;
    const lineCount = editor.getModel()?.getLineCount() ?? 0;
    decorations.current.set(
      findings
        .filter((f) => f.line_no !== null && f.line_no >= 1 && f.line_no <= lineCount)
        .map((f) => ({
          range: new monaco.Range(f.line_no!, 1, f.line_no!, 1),
          options: {
            isWholeLine: true,
            className: `finding-line-${f.severity}`,
            glyphMarginClassName: `finding-glyph-${f.severity}`,
            hoverMessage: {
              value: `**${f.finding_type.replaceAll("_", " ")}** (${f.detector}${f.confirmed ? "" : ", unverified"}): ${f.message ?? ""}`,
            },
          },
        })),
    );
  }, [findings, value]);

  useEffect(() => {
    if (focusLine && editorRef.current) {
      editorRef.current.revealLineInCenter(focusLine);
      editorRef.current.setPosition({ lineNumber: focusLine, column: 1 });
      editorRef.current.focus();
    }
  }, [focusLine]);

  return (
    <div className="overflow-hidden rounded-lg border border-line-strong">
      <Editor height={height} language="python" theme={theme === "dark" ? "h0-midnight" : "h0-paper"} value={value}
        onChange={(v) => onChange(v ?? "")} onMount={onMount}
        options={{
          minimap: { enabled: false }, fontSize: 13, glyphMargin: true, scrollBeyondLastLine: false,
          automaticLayout: true, tabSize: 4, renderWhitespace: "none",
          fontFamily: "'JetBrains Mono Variable', ui-monospace, Consolas, monospace",
          fontLigatures: false, padding: { top: 12 },
        }} />
    </div>
  );
}
