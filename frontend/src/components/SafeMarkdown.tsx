import React from "react";

interface SafeMarkdownProps {
  markdown: string;
  allowedUrls?: string[];
}

/**
 * CSP & URL-Sanitized Markdown Renderer (Spec v2.6 §2.1 & §9.3).
 *
 * Security invariants:
 * - Zero `dangerouslySetInnerHTML`.
 * - External Markdown images `![alt](url)` are stripped/blocked to prevent tracking-pixel
 *   prompt-injection exfiltration.
 * - Clickable `<a>` hyperlinks are ONLY permitted when the exact URL appears in `allowedUrls`
 *   (retrieved passages/filings) and uses `https:` or `http:`; all other links render as text.
 */
export const SafeMarkdown: React.FC<SafeMarkdownProps> = ({ markdown, allowedUrls = [] }) => {
  const allowSet = React.useMemo(() => new Set(allowedUrls.map((u) => u.trim())), [allowedUrls]);

  const renderInline = (text: string, keyPrefix: string): React.ReactNode[] => {
    // Strip markdown image syntax first (supporting single-level balanced parentheses in URLs)
    const cleaned = text.replace(
      /!\[([^\]]*)\]\((?:[^()\s]+|\([^()\s]*\))+\)/g,
      "[blocked-image: $1]",
    );
    const tokenRe =
      /(\[[^\]]+\]\((?:[^()\s]+|\([^()\s]*\))+\)|`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
    const nodes: React.ReactNode[] = [];
    let lastIdx = 0;
    let match: RegExpExecArray | null;
    let idx = 0;

    while ((match = tokenRe.exec(cleaned)) !== null) {
      if (match.index > lastIdx) {
        nodes.push(cleaned.slice(lastIdx, match.index));
      }
      const tok = match[0];
      const key = `${keyPrefix}-${idx++}`;
      if (tok.startsWith("[")) {
        const lm = /^\[([^\]]+)\]\(((?:[^()\s]+|\([^()\s]*\))+)\)$/.exec(tok);
        if (lm) {
          const label = lm[1];
          const href = lm[2].trim();
          const safeScheme = href.startsWith("https://") || href.startsWith("http://");
          if (safeScheme && allowSet.has(href)) {
            nodes.push(
              <a
                key={key}
                href={href}
                target="_blank"
                rel="noopener noreferrer nofollow"
                className="safe-link"
              >
                {label}
              </a>,
            );
          } else {
            nodes.push(
              <span key={key} className="blocked-link" title="Link restricted to retrieved sources">
                {label}
              </span>,
            );
          }
        } else {
          nodes.push(tok);
        }
      } else if (tok.startsWith("`")) {
        nodes.push(
          <code key={key} className="inline-code">
            {tok.slice(1, -1)}
          </code>,
        );
      } else if (tok.startsWith("**")) {
        nodes.push(<strong key={key}>{tok.slice(2, -2)}</strong>);
      } else if (tok.startsWith("*")) {
        nodes.push(<em key={key}>{tok.slice(1, -1)}</em>);
      }
      lastIdx = match.index + tok.length;
    }
    if (lastIdx < cleaned.length) {
      nodes.push(cleaned.slice(lastIdx));
    }
    return nodes;
  };

  const blocks = markdown.trim().split(/\n{2,}/);

  return (
    <div className="safe-markdown">
      {blocks.map((rawBlock, bIdx) => {
        const block = rawBlock.trim();
        if (!block) return null;
        const lines = block.split(/\r?\n/);

        // Markdown table
        if (
          lines.length >= 2 &&
          lines[0].trim().startsWith("|") &&
          /^\|?[\s:|-]+\|?$/.test(lines[1].trim())
        ) {
          const parseRow = (line: string) =>
            line
              .trim()
              .replace(/^\|/, "")
              .replace(/(?<!\\)\|$/, "")
              .split(/(?<!\\)\|/)
              .map((c) => c.replace(/\\\|/g, "|").trim());
          const headers = parseRow(lines[0]);
          const bodyRows = lines.slice(2).filter((l) => l.trim().includes("|")).map(parseRow);
          return (
            <div key={bIdx} className="md-table-wrap">
              <table className="md-table">
                <thead>
                  <tr>
                    {headers.map((h, hIdx) => (
                      <th key={hIdx}>{renderInline(h, `th-${bIdx}-${hIdx}`)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bodyRows.map((row, rIdx) => (
                    <tr key={rIdx}>
                      {row.map((cell, cIdx) => (
                        <td key={cIdx}>{renderInline(cell, `td-${bIdx}-${rIdx}-${cIdx}`)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }

        // Heading
        const hMatch = /^(#{1,4})\s+(.+)$/.exec(block);
        if (hMatch && lines.length === 1) {
          const level = hMatch[1].length;
          const content = renderInline(hMatch[2], `h-${bIdx}`);
          if (level === 1) return <h2 key={bIdx} className="md-h1">{content}</h2>;
          if (level === 2) return <h3 key={bIdx} className="md-h2">{content}</h3>;
          return <h4 key={bIdx} className="md-h3">{content}</h4>;
        }

        // Bullet list (or heading + bullets)
        if (lines.every((l) => /^[-*]\s+/.test(l.trim()))) {
          return (
            <ul key={bIdx} className="md-list">
              {lines.map((l, lIdx) => (
                <li key={lIdx}>{renderInline(l.trim().replace(/^[-*]\s+/, ""), `li-${bIdx}-${lIdx}`)}</li>
              ))}
            </ul>
          );
        }

        // Mixed heading line + bullet lines inside one block
        if (lines.length > 1 && lines.slice(1).every((l) => /^[-*]\s+/.test(l.trim()))) {
          return (
            <div key={bIdx} className="md-group">
              <div className="md-group-title">{renderInline(lines[0], `gt-${bIdx}`)}</div>
              <ul className="md-list">
                {lines.slice(1).map((l, lIdx) => (
                  <li key={lIdx}>
                    {renderInline(l.trim().replace(/^[-*]\s+/, ""), `gli-${bIdx}-${lIdx}`)}
                  </li>
                ))}
              </ul>
            </div>
          );
        }

        // Blockquote
        if (lines.every((l) => l.trim().startsWith(">"))) {
          return (
            <blockquote key={bIdx} className="md-quote">
              {renderInline(lines.map((l) => l.trim().replace(/^>\s?/, "")).join(" "), `q-${bIdx}`)}
            </blockquote>
          );
        }

        // Fenced code block
        if (block.startsWith("```") && block.endsWith("```")) {
          const inner = lines.slice(1, -1).join("\n");
          return (
            <pre key={bIdx} className="md-pre">
              <code>{inner}</code>
            </pre>
          );
        }

        return (
          <p key={bIdx} className="md-p">
            {renderInline(lines.join(" "), `p-${bIdx}`)}
          </p>
        );
      })}
    </div>
  );
};
