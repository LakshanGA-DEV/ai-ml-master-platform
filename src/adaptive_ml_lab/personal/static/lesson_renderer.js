"use strict";
/*
 * Academy content renderer. No HTML from Academy source is treated as markup.
 * The sole trusted markup in output is assembled here from escaped text.
 * Uses local MathJax for TeX math (when loaded); keeps plain TeX otherwise.
 */
(function (root) {
  const escapeHtml = (text) => String(text ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c]);

  const pythonWords = new Set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield self".split(" "));
  const otherWords = new Set("const let var function return if else for while class import export async await try catch throw new true false null undefined SELECT FROM WHERE JOIN ON GROUP BY ORDER LIMIT INSERT UPDATE DELETE CREATE TABLE".split(" "));

  // Tokenize before escaping; never place source code directly in HTML attributes.
  function highlightCode(text, lang) {
    const words = lang === "python" || lang === "py" ? pythonWords : otherWords;
    const tokens = /(?:#[^\n]*|\/\/[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b[A-Za-z_][A-Za-z_0-9]*\b|\b\d+(?:\.\d+)?\b)/g;
    let result = "", at = 0, m;
    while ((m = tokens.exec(text)) !== null) {
      result += escapeHtml(text.slice(at, m.index));
      const token = m[0];
      let klass = "";
      if (token.startsWith("#") || token.startsWith("//")) klass = "tok-comment";
      else if (token.startsWith("'") || token.startsWith('"')) klass = "tok-string";
      else if (/^\d/.test(token)) klass = "tok-number";
      else if (words.has(token)) klass = "tok-keyword";
      result += klass ? `<span class="${klass}">${escapeHtml(token)}</span>` : escapeHtml(token);
      at = tokens.lastIndex;
    }
    return result + escapeHtml(text.slice(at));
  }

  function inline(source) {
    // U+001E is removed from user text so it cannot forge a placeholder.
    const text = String(source ?? "").replace(/\x1e/g, "�");
    const stored = [];
    const stash = (html) => {
      const index = stored.push(html) - 1;
      return `\x1e${index}\x1e`;
    };
    let content = "", index = 0;
    // Inline code is deliberately protected from math and emphasis parsing.
    const protectedParts = /`([^`\n]+)`|\\\(([^\n]*?)\\\)|\$([^$\n]+)\$/g;
    let m;
    while ((m = protectedParts.exec(text)) !== null) {
      content += escapeHtml(text.slice(index, m.index));
      if (m[1] !== undefined) content += stash(`<code class="inline-code">${escapeHtml(m[1])}</code>`);
      else {
        const latex = m[2] !== undefined ? m[2] : m[3];
        // MathJax sees the TeX delimiters as text nodes, not as untrusted HTML.
        content += stash(`<span class="math-inline">\\(${escapeHtml(latex)}\\)</span>`);
      }
      index = protectedParts.lastIndex;
    }
    content += escapeHtml(text.slice(index));
    content = content
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
    return content.replace(/\x1e(\d+)\x1e/g, (_, k) => stored[Number(k)] || "");
  }

  function heading(line) {
    const m = /^(#{1,6})\s+(.+?)\s*$/.exec(line);
    if (!m) return "";
    const lvl = Math.min(6, m[1].length + 1);
    return `<h${lvl}>${inline(m[2])}</h${lvl}>`;
  }
  function listMarker(line) {
    const m = /^\s{0,3}([-+*]|\d+\.)\s+(.+)$/.exec(line);
    return m && {ordered: /\d/.test(m[1][0]), body: m[2]};
  }
  function tableCells(line) {
    return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
  }
  function tableDivider(line) {
    return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
  }
  function isMathStart(line) {
    const s = line.trim();
    return s.startsWith("$$") || s.startsWith("\\[");
  }
  function isBlockStart(lines, i) {
    const line = lines[i] || "";
    return /^\s*```/.test(line) || heading(line) || listMarker(line) ||
      /^\s*>\s?/.test(line) || isMathStart(line) ||
      (i + 1 < lines.length && line.includes("|") && tableDivider(lines[i + 1]));
  }

  function renderMarkdown(markdown) {
    const lines = String(markdown ?? "").replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    for (let i = 0; i < lines.length;) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      const fence = /^\s*```([\w+.-]*)\s*$/.exec(line);
      if (fence) {
        i++;
        const code = [];
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i++]);
        if (i < lines.length) i++;
        const lang = fence[1].toLowerCase();
        // Whitelist language values for the class attribute.
        const label = lang ? `<span class="code-language">${escapeHtml(lang)}</span>` : "";
        out.push(`<div class="code-container">${label}<pre class="code-block"><code>${highlightCode(code.join("\n"), lang)}</code></pre></div>`);
        continue;
      }
      if (isMathStart(line)) {
        const opening = line.trim().startsWith("$$") ? "$$" : "\\[";
        const closing = opening === "$$" ? "$$" : "\\]";
        let source = line.trim().slice(opening.length);
        let closed = false;
        const where = source.indexOf(closing);
        if (where >= 0) { source = source.slice(0, where); closed = true; }
        i++;
        while (!closed && i < lines.length) {
          const next = lines[i++];
          const at = next.indexOf(closing);
          if (at >= 0) { source += "\n" + next.slice(0, at); closed = true; }
          else source += "\n" + next;
        }
        out.push(`<div class="math-block" role="math">\\[${escapeHtml(source.trim())}\\]</div>`);
        continue;
      }
      const head = heading(line);
      if (head) { out.push(head); i++; continue; }
      if (line.includes("|") && i + 1 < lines.length && tableDivider(lines[i + 1])) {
        const cols = tableCells(line);
        let html = "<div class=\"table-scroll\"><table class=\"academy-table\"><thead><tr>" +
          cols.map((x) => `<th scope="col">${inline(x)}</th>`).join("") + "</tr></thead><tbody>";
        i += 2;
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          const cells = tableCells(lines[i++]);
          html += "<tr>" + cols.map((_, k) => `<td>${inline(cells[k] || "")}</td>`).join("") + "</tr>";
        }
        out.push(html + "</tbody></table></div>");
        continue;
      }
      const marker = listMarker(line);
      if (marker) {
        const ordered = marker.ordered, tag = ordered ? "ol" : "ul", items = [];
        while (i < lines.length) {
          const next = listMarker(lines[i]);
          if (!next || next.ordered !== ordered) break;
          items.push(`<li>${inline(next.body)}</li>`);
          i++;
        }
        out.push(`<${tag}>${items.join("")}</${tag}>`);
        continue;
      }
      if (/^\s*>\s?/.test(line)) {
        const quotes = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) quotes.push(lines[i++].replace(/^\s*>\s?/, ""));
        out.push(`<blockquote>${inline(quotes.join(" "))}</blockquote>`);
        continue;
      }
      const paragraph = [];
      while (i < lines.length && lines[i].trim() && (paragraph.length === 0 || !isBlockStart(lines, i))) {
        paragraph.push(lines[i++].trim());
      }
      out.push(`<p>${inline(paragraph.join(" "))}</p>`);
    }
    return `<div class="lesson-md">${out.join("\n")}</div>`;
  }

  // Avoid overlapping MathJax typesetting tasks when the user navigates rapidly.
  let typesetQueue = Promise.resolve();
  function typeset(element) {
    if (!root.MathJax || typeof root.MathJax.typesetPromise !== "function") return Promise.resolve();
    typesetQueue = typesetQueue.catch(() => {}).then(() => root.MathJax.typesetPromise([element]));
    return typesetQueue;
  }

  const renderer = { renderMarkdown, inline, escapeHtml, highlightCode, typeset };
  root.AcademyRenderer = renderer;
  if (typeof module !== "undefined" && module.exports) module.exports = renderer;
})(typeof window === "undefined" ? globalThis : window);
