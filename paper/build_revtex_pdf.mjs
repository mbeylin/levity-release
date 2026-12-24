#!/usr/bin/env node
/**
 * Builds a publication-ready REVTeX 4.2 (APS / PRD arXiv preprint) LaTeX file
 * and compiles it via pdflatex directly from the canonical Markdown manuscript:
 *   cosmic_levity_paper.md
 * -> cosmic_levity_paper.tex
 * -> cosmic_levity_paper.pdf
 *
 * Uses the vector PDF figures (figures/fig1..fig7.pdf) and booktabs + adjustbox
 * so no table or figure ever overflows the text width.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execSync } from "node:child_process";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const MD_PATH = path.join(ROOT, "cosmic_levity_paper.md");
const TEX_PATH = path.join(ROOT, "cosmic_levity_paper.tex");

const md = fs.readFileSync(MD_PATH, "utf8");
const lines = md.split(/\r?\n/);

// ---------------------------------------------------------------------------
// Inline Markdown -> LaTeX converter (strictly protecting math spans)
// ---------------------------------------------------------------------------
function unicodeToLatexProse(str) {
  return str
    .replace(/—/g, "---")
    .replace(/–/g, "--")
    .replace(/−/g, "$-$")
    .replace(/×/g, "$\\times$")
    .replace(/±/g, "$\\pm$")
    .replace(/≈/g, "$\\approx$")
    .replace(/≤/g, "$\\le$")
    .replace(/≥/g, "$\\ge$")
    .replace(/≡/g, "$\\equiv$")
    .replace(/≠/g, "$\\ne$")
    .replace(/→/g, "$\\to$")
    .replace(/⇒/g, "$\\Rightarrow$")
    .replace(/∈/g, "$\\in$")
    .replace(/∞/g, "$\\infty$")
    .replace(/·/g, "$\\cdot$")
    .replace(/ℓ/g, "$\\ell$")
    .replace(/α/g, "$\\alpha$")
    .replace(/β/g, "$\\beta$")
    .replace(/γ/g, "$\\gamma$")
    .replace(/δ/g, "$\\delta$")
    .replace(/ε/g, "$\\epsilon$")
    .replace(/η/g, "$\\eta$")
    .replace(/θ/g, "$\\theta$")
    .replace(/κ/g, "$\\kappa$")
    .replace(/λ/g, "$\\lambda$")
    .replace(/μ/g, "$\\mu$")
    .replace(/ν/g, "$\\nu$")
    .replace(/ξ/g, "$\\xi$")
    .replace(/π/g, "$\\pi$")
    .replace(/ρ/g, "$\\rho$")
    .replace(/σ/g, "$\\sigma$")
    .replace(/τ/g, "$\\tau$")
    .replace(/φ/g, "$\\phi$")
    .replace(/χ/g, "$\\chi$")
    .replace(/ψ/g, "$\\psi$")
    .replace(/ω/g, "$\\omega$")
    .replace(/Δ/g, "$\\Delta$")
    .replace(/Θ/g, "$\\Theta$")
    .replace(/Λ/g, "$\\Lambda$")
    .replace(/Ξ/g, "$\\Xi$")
    .replace(/Π/g, "$\\Pi$")
    .replace(/Σ/g, "$\\Sigma$")
    .replace(/Φ/g, "$\\Phi$")
    .replace(/Ψ/g, "$\\Psi$")
    .replace(/Ω/g, "$\\Omega$")
    .replace(/⊙/g, "$\\odot$")
    .replace(/ä/g, '\\"{a}')
    .replace(/ö/g, '\\"{o}')
    .replace(/ï/g, '\\"{i}')
    .replace(/á/g, "\\'{a}")
    .replace(/é/g, "\\'{e}")
    .replace(/É/g, "\\'{E}")
    .replace(/ê/g, "\\^{e}")
    .replace(/è/g, "\\`{e}")
    .replace(/í/g, "\\'{i}")
    .replace(/ó/g, "\\'{o}")
    .replace(/š/g, "\\v{s}")
    .replace(/ü/g, '\\"{u}')
    .replace(/“/g, "``")
    .replace(/”/g, "''")
    .replace(/‘/g, "`")
    .replace(/’/g, "'");
}

function escapeLatexText(s) {
  let out = s
    .replace(/\\\*/g, "*")
    .replace(/\\/g, "\\textbackslash{}")
    .replace(/([%&#_{}])/g, "\\$1")
    .replace(/~/g, "\\textasciitilde{}")
    .replace(/\^/g, "\\textasciicircum{}");
  out = unicodeToLatexProse(out);
  return out;
}

function toPlainBookmark(mdStr) {
  return mdStr
    .replace(/\$([^$]+)\$/g, (_, m) =>
      m
        .replace(/\\mathrm\{([^}]*)\}/g, "$1")
        .replace(/\\rm\s*/g, "")
        .replace(/\\alpha/g, "alpha")
        .replace(/\\beta/g, "beta")
        .replace(/\\gamma/g, "gamma")
        .replace(/\\delta/g, "delta")
        .replace(/\\Delta/g, "Delta")
        .replace(/\\Lambda/g, "Lambda")
        .replace(/\\sigma/g, "sigma")
        .replace(/\\kappa/g, "kappa")
        .replace(/\\ln/g, "ln")
        .replace(/\\approx/g, "~")
        .replace(/\\simeq/g, "~")
        .replace(/\\,/g, " ")
        .replace(/\\;/g, " ")
        .replace(/\\%/g, " percent")
        .replace(/\\_/g, "")
        .replace(/[_^]/g, "")
        .replace(/[{}]/g, "")
    )
    .replace(/[`*]/g, "")
    .replace(/—/g, " - ")
    .replace(/–/g, "-")
    .replace(/(?<!\\)%/g, " percent")
    .replace(/&/g, "\\&")
    .replace(/#/g, "\\#")
    .replace(/\s+/g, " ")
    .trim();
}

function headingLatex(raw) {
  const rich = convertInline(raw);
  if (!raw.includes("$") && !/[α-ωΑ-Ωℓ×±≈≤≥≡≠→∞]/.test(raw)) return rich;
  return `\\texorpdfstring{${rich}}{${toPlainBookmark(raw)}}`;
}

function convertInline(text) {
  // Tokenize into math ($...$), code (`...`), links ([label](url)), bold (**...**), italic (*...*)
  // First protect inline math $...$ and code `...`
  const tokens = [];
  let i = 0;
  let buf = "";

  function flushBuf() {
    if (buf.length > 0) {
      tokens.push({ type: "text", val: buf });
      buf = "";
    }
  }

  while (i < text.length) {
    if (text[i] === "$" && text[i - 1] !== "\\") {
      // Find matching unescaped $
      let j = i + 1;
      while (j < text.length && !(text[j] === "$" && text[j - 1] !== "\\")) j++;
      if (j < text.length) {
        flushBuf();
        let mathContent = text.slice(i + 1, j);
        // Clean any stray unicode inside math just in case
        mathContent = mathContent
          .replace(/−/g, "-")
          .replace(/–/g, "--")
          .replace(/×/g, "\\times ")
          .replace(/∈/g, "\\in ")
          .replace(/≤/g, "\\le ")
          .replace(/≥/g, "\\ge ")
          .replace(/≡/g, "\\equiv ")
          .replace(/≠/g, "\\ne ")
          .replace(/→/g, "\\to ");
        tokens.push({ type: "math", val: `$${mathContent}$` });
        i = j + 1;
        continue;
      }
    }
    if (text[i] === "`") {
      let j = text.indexOf("`", i + 1);
      if (j !== -1) {
        flushBuf();
        tokens.push({ type: "code", val: text.slice(i + 1, j) });
        i = j + 1;
        continue;
      }
    }
    buf += text[i];
    i++;
  }
  flushBuf();

  // Now process markdown links, bold, and italic inside text tokens (preserving math & code placeholders)
  let stitched = "";
  const stash = [];
  for (const tok of tokens) {
    if (tok.type === "math") {
      const id = `@@MATH${stash.length}@@`;
      stash.push(tok.val);
      stitched += id;
    } else if (tok.type === "code") {
      const id = `@@CODE${stash.length}@@`;
      const raw = tok.val;
      // Make arXiv IDs clickable hyperlinks!
      if (/^arXiv:[0-9.v]+$/i.test(raw)) {
        const arxivId = raw.replace(/^arXiv:/i, "");
        stash.push(`\\href{https://arxiv.org/abs/${arxivId}}{\\texttt{${escapeLatexText(raw)}}}`);
      } else {
        const breakable = escapeLatexText(raw)
          .replace(/--/g, "-{}-")
          .replace(/\\_/g, "\\_\\allowbreak{}")
          .replace(/\./g, ".\\allowbreak{}");
        stash.push(`{\\small\\texttt{${breakable}}}`);
      }
      stitched += id;
    } else {
      stitched += tok.val;
    }
  }

  // Strip figure format links like ([PNG](...) · [Vector SVG](...) · [Vector PDF](...)) or ([PNG](...) · [Vector PDF](...))
  stitched = stitched.replace(/\s*\(\[PNG\]\([^)]+\)(?:\s*·\s*\[Vector SVG\]\([^)]+\))?\s*·\s*\[Vector PDF\]\([^)]+\)\)/g, "");

  // Replace markdown links [label](target)
  stitched = stitched.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, label, url) => {
    const id = `@@LINK${stash.length}@@`;
    if (/^https?:\/\//.test(url)) {
      stash.push(`\\href{${url}}{${convertFormattedFragment(label, stash)}}`);
    } else {
      // Local repo artifact reference -> clean breakable monospace label
      const breakable = escapeLatexText(label).replace(/\\_/g, "\\_\\allowbreak{}");
      stash.push(`\\texttt{${breakable}}`);
    }
    return id;
  });

  // Escape & format bold/italic on remaining text
  let result = convertFormattedFragment(stitched, stash);

  // Restore stashed tokens (may be nested once)
  for (let pass = 0; pass < 3; pass++) {
    result = result.replace(/@@(?:MATH|CODE|LINK)(\d+)@@/g, (_m, idx) => stash[Number(idx)]);
  }
  // Convert internal equation references Eq. (N) / Eqs. (N)-(M) into genuine LaTeX \eqref{eq:N},
  // skipping literature citations like "Gnedin (2000) Eq. (4)".
  result = result.replace(/(?<!Gnedin \(2000\) )Eq\.\s*\((\d+)\)/g, "Eq.~\\eqref{eq:$1}");
  result = result.replace(/Eqs\.\s*\((\d+)\)(?:--|–|-)(\(\d+\))/g, (_m, a, b) => `Eqs.~\\eqref{eq:${a}}--\\eqref{eq:${b.slice(1, -1)}}`);
  result = result.replace(/Eqs\.\s*\((\d+)\),\s*\((\d+)\),\s*\((\d+)\),\s*and\s*\((\d+)\)/g, "Eqs.~\\eqref{eq:$1}, \\eqref{eq:$2}, \\eqref{eq:$3}, and \\eqref{eq:$4}");
  return result;
}

function convertFormattedFragment(frag, stash) {
  // Handle **bold** (allowing nested *italic* inside bold!) and *italic* without touching @@...@@ placeholders
  const parts = [];
  const regex = /(\*\*([\s\S]+?)\*\*|\*([^*]+)\*|@@(?:MATH|CODE|LINK)\d+@@)/g;
  let last = 0;
  let m;
  while ((m = regex.exec(frag)) !== null) {
    if (m.index > last) {
      parts.push(escapeLatexText(frag.slice(last, m.index)));
    }
    if (m[0].startsWith("@@")) {
      parts.push(m[0]);
    } else if (m[2] !== undefined) {
      parts.push(`{\\bfseries\\boldmath ${convertFormattedFragment(m[2], stash)}}`);
    } else if (m[3] !== undefined) {
      parts.push(`\\textit{${convertFormattedFragment(m[3], stash)}}`);
    }
    last = regex.lastIndex;
  }
  if (last < frag.length) {
    parts.push(escapeLatexText(frag.slice(last)));
  }
  return parts.join("");
}

// ---------------------------------------------------------------------------
// Parse document sections
// ---------------------------------------------------------------------------
let title = "On the Origin of Cosmic Acceleration: Cosmic Levity and the Gravitational Relaxation of Spacetime";
let author = "Mark Beylin";
let dateStr = "November 2026";
let abstractParas = [];
let bodyLatex = [];
let inAbstract = false;
let appendixStarted = false;
let inReferences = false;
let refItems = [];

function splitTableRow(rawLine) {
  const s = rawLine.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cells = [];
  let cur = "";
  let inMath = false;
  let inCode = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === "$" && s[i - 1] !== "\\" && !inCode) {
      inMath = !inMath;
      cur += ch;
    } else if (ch === "`" && !inMath) {
      inCode = !inCode;
      cur += ch;
    } else if (ch === "|" && !inMath && !inCode) {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

function parseTable(startIdx, customLabel = null) {
  const rows = [];
  let idx = startIdx;
  while (idx < lines.length && lines[idx].trim().startsWith("|")) {
    rows.push(splitTableRow(lines[idx]));
    idx++;
  }
  // Row 0 = header, Row 1 = alignment (---), Rows 2+ = data
  if (rows.length < 2) return { latex: "", nextIdx: idx, envName: "table" };
  const headers = rows[0];
  const alignRow = rows[1];
  const dataRows = rows.slice(2);
  const aligns = alignRow.map((a) => {
    if (a.startsWith(":") && a.endsWith(":")) return "c";
    if (a.endsWith(":")) return "r";
    return "l";
  });
  const ncols = headers.length;

  // Measure max stripped text length per column so we wrap long prose columns
  // with tabularx Y columns instead of micro-shrinking font size down to 4-5pt!
  const colMaxLen = Array.from({ length: ncols }, (_, c) => {
    let mx = headers[c].replace(/\$[^$]*\$/g, "XXXX").replace(/[*`]/g, "").length;
    for (const r of dataRows) {
      const cell = (r[c] ?? "").replace(/\$[^$]*\$/g, "XXXX").replace(/[*`]/g, "");
      mx = Math.max(mx, cell.length);
    }
    return mx;
  });

  // Clean single-column table placement ([htbp] so tables sit right alongside their prose!)
  const isWide = ncols >= 13;
  const envName = isWide ? "sidewaystable" : "table";
  const useTabularX = !isWide && ncols <= 7;

  let out = [];
  out.push(`\\begin{${envName}}[htbp]`);
  out.push("\\centering");
  if (customLabel) {
    out.push(`\\renewcommand{\\thetable}{${customLabel}}`);
  }

  if (useTabularX) {
    // Compute proportional p{...} widths for text-heavy columns cleanly within single-column \textwidth
    const compactCols = aligns.map((al, c) => colMaxLen[c] < 18);
    const nCompact = compactCols.filter(Boolean).length;
    const availFrac = Math.max(0.45, 0.94 - nCompact * 0.11);
    const wrapWeights = colMaxLen.map((L, c) => (compactCols[c] ? 0 : Math.sqrt(Math.max(12, L))));
    const sumW = wrapWeights.reduce((a, b) => a + b, 0);

    const colSpecs = aligns.map((al, c) => {
      if (compactCols[c] || sumW === 0) return al;
      const frac = Math.max(0.11, (availFrac * wrapWeights[c]) / sumW).toFixed(3);
      return `p{${frac}\\textwidth}`;
    });
    out.push("\\small");
    out.push("\\begin{adjustbox}{max width=\\textwidth}");
    out.push(`\\begin{tabular}{${colSpecs.join("")}}`);
    out.push("\\toprule");
    out.push(
      headers
        .map((h, c) =>
          compactCols[c]
            ? `{\\bfseries\\boldmath ${convertInline(h)}}`
            : `{\\raggedright\\bfseries\\boldmath ${convertInline(h)}\\par}`
        )
        .join(" & ") + " \\\\"
    );
    out.push("\\midrule");
    for (const r of dataRows) {
      const padded = Array.from({ length: ncols }, (_, k) =>
        compactCols[k] ? convertInline(r[k] ?? "") : `{\\raggedright ${convertInline(r[k] ?? "")}\\par}`
      );
      out.push(padded.join(" & ") + " \\\\");
    }
    out.push("\\bottomrule");
    out.push("\\end{tabular}");
    out.push("\\end{adjustbox}");
  } else {
    const fontCmd = ncols >= 10 ? "\\footnotesize" : "\\small";
    const maxW = isWide ? "\\textheight" : "\\textwidth";
    out.push(fontCmd);
    out.push("\\setlength{\\tabcolsep}{4.5pt}");
    out.push(`\\begin{adjustbox}{max width=${maxW}}`);
    out.push(`\\begin{tabular}{${aligns.join("")}}`);
    out.push("\\toprule");
    out.push(headers.map((h) => `\\textbf{${convertInline(h)}}`).join(" & ") + " \\\\");
    out.push("\\midrule");
    for (const r of dataRows) {
      const padded = Array.from({ length: ncols }, (_, k) => convertInline(r[k] ?? ""));
      out.push(padded.join(" & ") + " \\\\");
    }
    out.push("\\bottomrule");
    out.push("\\end{tabular}");
    out.push("\\end{adjustbox}");
  }
  return { latex: out, nextIdx: idx, envName };
}

let eqCount = 0;

function wrapDisplayMathGroup(exprs) {
  // Single-column layout: every equation flows naturally straight down the page (zero widetext zig-zags!).
  if (exprs.length > 1) {
    const linesOut = exprs.map((e) => {
      eqCount++;
      return `${e} \\label{eq:${eqCount}}`;
    });
    return `\\begin{gather}\n${linesOut.join(" \\\\\n")}\n\\end{gather}`;
  }
  const inner = exprs[0];
  eqCount++;
  const lbl = `\\label{eq:${eqCount}}`;
  if (inner.length > 185 && !inner.includes("\\begin{aligned}")) {
    return `\\begin{equation}${lbl}\n\\resizebox{\\ifdim\\width>0.92\\textwidth 0.92\\textwidth\\else\\width\\fi}{!}{$\\displaystyle ${inner}$}\n\\end{equation}`;
  }
  return `\\begin{equation}${lbl}\n${inner}\n\\end{equation}`;
}

// Helper for indented math inside lists
function wrapIndentedMath(inner) {
  if (inner.length > 68) {
    return `\\[\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{$\\displaystyle ${inner}$}\\]`;
  }
  return `\\[${inner}\\]`;
}

let pendingTableCaption = null;
let pendingTableLabel = null;
let idx = 0;

while (idx < lines.length) {
  const line = lines[idx];
  const trimmed = line.trim();

  // Top title / author / date
  if (idx === 0 && trimmed.startsWith("# ")) {
    title = trimmed.slice(2).trim();
    idx++;
    continue;
  }
  if (idx < 8 && trimmed.startsWith("**") && trimmed.endsWith("**")) {
    author = trimmed.slice(2, -2).trim();
    idx++;
    continue;
  }
  if (idx < 8 && /^[A-Z][a-z]+(\s+\d{1,2},)?\s+\d{4}$/.test(trimmed)) {
    dateStr = trimmed;
    idx++;
    continue;
  }
  if (idx < 8 && trimmed === "---") {
    idx++;
    continue;
  }

  // Abstract block
  if (trimmed === "## Abstract") {
    inAbstract = true;
    idx++;
    continue;
  }
  if (inAbstract) {
    if (trimmed === "---" || trimmed.startsWith("# ")) {
      inAbstract = false;
      if (trimmed === "---") {
        idx++;
        continue;
      }
    } else if (trimmed.length > 0) {
      if (trimmed.startsWith("$$") && trimmed.endsWith("$$")) {
        const inner = trimmed.slice(2, -2).trim();
        abstractParas.push(`\\[${inner}\\]`);
      } else {
        abstractParas.push(convertInline(trimmed));
      }
      idx++;
      continue;
    } else {
      idx++;
      continue;
    }
  }

  // Horizontal rules -> ignore
  if (trimmed === "---") {
    idx++;
    continue;
  }

  // Part headings (# Part I. ...)
  if (trimmed.startsWith("# ")) {
    const partTitle = trimmed.slice(2).trim();
    bodyLatex.push(`\n\\vspace{1.2em}\\noindent{\\large\\bfseries\\MakeUppercase{${convertInline(partTitle)}}}\\vspace{0.4em}\n`);
    idx++;
    continue;
  }

  // Section headings (## ...)
  if (trimmed.startsWith("## ")) {
    const secRaw = trimmed.slice(3).trim();
    if (secRaw.startsWith("Appendix ") && !appendixStarted) {
      appendixStarted = true;
      bodyLatex.push("\n\\appendix\n\\renewcommand{\\thesection}{\\Alph{section}}\n\\renewcommand{\\thesubsection}{\\thesection.\\arabic{subsection}}\n");
    }
    const cleanTitle = secRaw
      .replace(/^Appendix [A-Z]\.\s*/, "")
      .replace(/^\d+\.\s*/, "");
    bodyLatex.push(`\n\\section{${headingLatex(cleanTitle)}}\n`);
    idx++;
    continue;
  }

  // Subsection headings (### ...)
  if (trimmed.startsWith("### ")) {
    const subRaw = trimmed.slice(4).trim();
    // Table title heading (capture exact label e.g. 0, 1a, 1, 6A, 6B, B.1)!
    const tabMatch = subRaw.match(/^Table\s+([0-9A-Za-z.]+)\.\s*(.*)$/);
    if (tabMatch) {
      pendingTableLabel = tabMatch[1];
      pendingTableCaption = tabMatch[2];
      idx++;
      continue;
    }
    // References subsection!
    if (/^B\.2\s+References$/.test(subRaw) || subRaw === "References") {
      inReferences = true;
      idx++;
      continue;
    }
    const cleanSub = subRaw.replace(/^[A-Z0-9]+\.\d+\s+/, "");
    if (cleanSub === "Acknowledgments") {
      // Keep Acknowledgments heading + its short paragraph together on one page (zero hanging lines!)
      bodyLatex.push(`\n\\Needspace{10\\baselineskip}\n\\section*{${headingLatex(cleanSub)}}\n`);
    } else if (cleanSub === "Data and Code Availability") {
      bodyLatex.push(`\n\\section*{${headingLatex(cleanSub)}}\n`);
    } else {
      bodyLatex.push(`\n\\subsection{${headingLatex(cleanSub)}}\n`);
    }
    idx++;
    continue;
  }

  // Sub-subsection heading (#### ...)
  if (trimmed.startsWith("#### ")) {
    const subsubRaw = trimmed.slice(5).trim();
    bodyLatex.push(`\n\\subsubsection*{${headingLatex(subsubRaw)}}\n`);
    idx++;
    continue;
  }

  // References collection
  if (inReferences) {
    if (/^\d+\.\s+/.test(trimmed)) {
      refItems.push(trimmed.replace(/^\d+\.\s+/, ""));
    }
    idx++;
    continue;
  }

  // Display math block ($$...$$ single line or multiline; auto-groups consecutive equations!)
  if (trimmed.startsWith("$$")) {
    const exprs = [];
    while (idx < lines.length && lines[idx].trim().startsWith("$$")) {
      const curT = lines[idx].trim();
      if (curT.endsWith("$$") && curT.length > 4) {
        exprs.push(curT.slice(2, -2).trim());
        idx++;
      } else {
        let mathLines = [curT.slice(2)];
        idx++;
        while (idx < lines.length && !lines[idx].trim().endsWith("$$")) {
          mathLines.push(lines[idx]);
          idx++;
        }
        if (idx < lines.length) {
          mathLines.push(lines[idx].trim().slice(0, -2));
          idx++;
        }
        exprs.push(mathLines.join("\n").trim());
      }
    }
    bodyLatex.push(wrapDisplayMathGroup(exprs));
    continue;
  }

  // Markdown figure + immediately following blockquote caption!
  const imgMatch = trimmed.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
  if (imgMatch) {
    const alt = imgMatch[1];
    const relPath = imgMatch[2].replace(/\.png$/, ".pdf");
    // Look ahead for caption blockquote
    let capText = alt;
    let j = idx + 1;
    while (j < lines.length && lines[j].trim() === "") j++;
    if (j < lines.length && lines[j].trim().startsWith("> **Figure")) {
      capText = lines[j]
        .trim()
        .replace(/^>\s*/, "")
        .replace(/^\*\*Figure\s+\d+\.\*\*\s*/, "");
      idx = j + 1;
    } else if (
      j < lines.length &&
      /^\*Figure\s+\d+[:.]/.test(lines[j].trim()) &&
      lines[j].trim().endsWith("*")
    ) {
      capText = lines[j]
        .trim()
        .replace(/^\*/, "")
        .replace(/\*$/, "")
        .replace(/^Figure\s+\d+[:.]\s*/, "");
      idx = j + 1;
    } else {
      idx++;
    }
    bodyLatex.push(
      [
        "\\begin{figure}[htbp]",
        "\\centering",
        `\\includegraphics[width=0.98\\textwidth]{${relPath}}`,
        `\\caption{${convertInline(capText)}}`,
        "\\end{figure}",
      ].join("\n")
    );
    continue;
  }

  // Markdown Table (automatically attaches immediately following *Note...* / *$^\dagger$...* inside the table float!)
  if (trimmed.startsWith("|")) {
    const { latex: tLines, nextIdx, envName } = parseTable(idx, pendingTableLabel);
    if (pendingTableCaption) {
      // Insert caption right after \centering (and optional \renewcommand{\thetable})
      const insertAt = pendingTableLabel ? 3 : 2;
      tLines.splice(insertAt, 0, `\\caption{${convertInline(pendingTableCaption)}}`);
      pendingTableCaption = null;
      pendingTableLabel = null;
    }
    let jNote = nextIdx;
    while (jNote < lines.length && lines[jNote].trim() === "") jNote++;
    if (
      jNote < lines.length &&
      /^\*(?:Note|\$\^\\dagger\$)/.test(lines[jNote].trim()) &&
      lines[jNote].trim().endsWith("*")
    ) {
      const noteRaw = lines[jNote].trim().slice(1, -1);
      tLines.push(
        `\\vspace{0.35em}\\par\\begin{minipage}{0.98\\textwidth}\\footnotesize\\raggedright ${convertInline(noteRaw)}\\end{minipage}`
      );
      idx = jNote + 1;
    } else {
      idx = nextIdx;
    }
    tLines.push(`\\end{${envName}}`);
    bodyLatex.push(tLines.join("\n"));
    continue;
  }

  // Blockquote (e.g. The Principle of Cosmic Levity -> classic REVTeX quote)
  if (trimmed.startsWith("> ")) {
    const qLines = [];
    while (idx < lines.length && lines[idx].trim().startsWith("> ")) {
      qLines.push(lines[idx].trim().slice(2));
      idx++;
    }
    bodyLatex.push(
      `\\Needspace{7\\baselineskip}\n\\begin{quote}\n\\noindent ${convertInline(qLines.join(" "))}\n\\end{quote}`
    );
    continue;
  }

  // Numbered list (1. ..., 2. ... — supporting indented math/sub-bullets and preserved start index across display math)
  if (/^\d+\.\s+/.test(trimmed)) {
    const startNum = Number(trimmed.match(/^(\d+)\.\s+/)[1]);
    const items = [];
    while (idx < lines.length) {
      const cur = lines[idx];
      const curT = cur.trim();
      if (/^\d+\.\s+/.test(curT)) {
        items.push([curT.replace(/^\d+\.\s+/, "")]);
        idx++;
      } else if (cur.startsWith("   ") && curT.length > 0 && items.length > 0) {
        items[items.length - 1].push(curT);
        idx++;
      } else {
        break;
      }
    }
    let enumBlock = [startNum > 1 ? `\\begin{enumerate}[start=${startNum}]` : "\\begin{enumerate}"];
    for (const segs of items) {
      const formattedSegs = [];
      let subBullets = [];
      const flushSub = () => {
        if (subBullets.length > 0) {
          formattedSegs.push(
            "\\begin{itemize}\n" +
              subBullets.map((b) => `\\item ${convertInline(b)}`).join("\n") +
              "\n\\end{itemize}"
          );
          subBullets = [];
        }
      };
      for (const seg of segs) {
        if (seg.startsWith("$$") && seg.endsWith("$$")) {
          flushSub();
          formattedSegs.push(wrapIndentedMath(seg.slice(2, -2).trim()));
        } else if (seg.startsWith("- ")) {
          subBullets.push(seg.slice(2));
        } else {
          flushSub();
          formattedSegs.push(convertInline(seg));
        }
      }
      flushSub();
      enumBlock.push(`\\item ${formattedSegs.join("\n")}`);
    }
    enumBlock.push("\\end{enumerate}");
    bodyLatex.push(enumBlock.join("\n"));
    continue;
  }

  // Unordered list (- ...)
  if (trimmed.startsWith("- ")) {
    const items = [];
    while (idx < lines.length && lines[idx].trim().startsWith("- ")) {
      items.push(lines[idx].trim().slice(2));
      idx++;
    }
    bodyLatex.push(
      "\\begin{itemize}\n" +
        items.map((it) => `\\item ${convertInline(it)}`).join("\n") +
        "\n\\end{itemize}"
    );
    continue;
  }

  // Blank line
  if (trimmed === "") {
    idx++;
    continue;
  }

  // Ordinary paragraph
  const pLines = [trimmed];
  idx++;
  while (
    idx < lines.length &&
    lines[idx].trim() !== "" &&
    !lines[idx].trim().startsWith("#") &&
    !lines[idx].trim().startsWith("|") &&
    !lines[idx].trim().startsWith("$$") &&
    !lines[idx].trim().startsWith("> ") &&
    !lines[idx].trim().startsWith("- ") &&
    !lines[idx].trim().startsWith("![") &&
    !/^\d+\.\s+/.test(lines[idx].trim()) &&
    lines[idx].trim() !== "---"
  ) {
    pLines.push(lines[idx].trim());
    idx++;
  }
  bodyLatex.push(convertInline(pLines.join(" ")) + "\n");
}

// Assemble exact v1/v2 classic REVTeX 4.2 single-column APS PRD arXiv preprint LaTeX
// (identical visual DNA to v1/v2: lmodern, classic REVTeX headings, tightenlines + raggedbottom for zero awkward whitespace!)
const tex = `\\documentclass[aps,prd,onecolumn,11pt,tightenlines,nofootinbib,floatfix]{revtex4-2}

\\usepackage[utf8]{inputenc}
\\usepackage[T1]{fontenc}
\\usepackage{lmodern}
\\usepackage{microtype}
\\usepackage{amsmath,amssymb,amsfonts,mathrsfs}
\\usepackage{graphicx}
\\usepackage{booktabs}
\\usepackage{adjustbox}
\\usepackage{rotating}
\\usepackage{enumitem}
\\usepackage{placeins}
\\usepackage{needspace}
\\usepackage{xcolor}
\\usepackage{silence}
\\WarningFilter{nameref}{The definition of \\label has changed!}
\\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black,pdftitle={${title.replace(/[{}]/g, "")}},pdfauthor={Mark Beylin},pdfsubject={Cosmology, Modified Gravity, Dark Energy, Structure Formation}]{hyperref}

\\makeatletter
\\def\\Dated@name{}
\\def\\frontmatter@title@above{\\vspace*{0.55in}}
\\def\\frontmatter@title@below{\\addvspace{18pt}}
\\def\\frontmatter@RRAPformat#1{\\vskip 14pt\\begingroup\\centering\\small \\@date\\par\\endgroup\\vskip 28pt}
\\setlength{\\@fptop}{0pt}
\\setlength{\\@fpsep}{16pt}
\\setlength{\\@fpbot}{0pt plus 1fil}
\\makeatother

\\raggedbottom
\\widowpenalty=10000
\\clubpenalty=10000
\\setlist{leftmargin=2.0em, itemsep=4pt, topsep=5pt, parsep=0pt, partopsep=0pt}
\\renewcommand{\\arraystretch}{1.18}
\\renewcommand{\\thesection}{\\arabic{section}}
\\renewcommand{\\thesubsection}{\\thesection.\\arabic{subsection}}
\\renewcommand{\\thetable}{\\arabic{table}}

\\setlength{\\parskip}{0.35em}
\\setlength{\\tabcolsep}{5pt}
\\setlength{\\textfloatsep}{14pt plus 2pt minus 2pt}
\\setlength{\\intextsep}{14pt plus 2pt minus 2pt}
\\renewcommand{\\topfraction}{0.88}
\\renewcommand{\\bottomfraction}{0.80}
\\renewcommand{\\textfraction}{0.12}
\\renewcommand{\\floatpagefraction}{0.75}
\\emergencystretch=2em

\\begin{document}

\\title{${convertInline(title)}}
\\author{${author}}
\\affiliation{Independent Researcher}
\\date{${dateStr}}

\\begin{abstract}
\\linespread{1.16}\\selectfont
${abstractParas.join("\n\n")}
\\end{abstract}

\\maketitle
\\clearpage

${bodyLatex.join("\n\n")}

\\FloatBarrier
\\begingroup
\\raggedright
\\setlength{\\bibsep}{1.5pt}
\\let\\olditem\\bibitem
\\renewcommand{\\bibitem}[1]{\\vspace{-2.8pt}\\olditem{#1}}
\\begin{thebibliography}{99}
${refItems.map((r, k) => `\\bibitem{ref${k + 1}} ${convertInline(r)}`).join("\n")}
\\end{thebibliography}
\\endgroup

\\end{document}
`;

fs.writeFileSync(TEX_PATH, tex, "utf8");
console.log(`Wrote REVTeX 4.2 source: ${TEX_PATH} (${tex.split("\n").length} lines, ${refItems.length} references)`);

// Compile twice with pdflatex (for cross-references & hyperref)
for (let pass = 1; pass <= 2; pass++) {
  console.log(`Running pdflatex pass ${pass}...`);
  execSync(
    `${fs.existsSync("/Library/TeX/texbin/pdflatex") ? "/Library/TeX/texbin/pdflatex" : "pdflatex"} -interaction=nonstopmode -halt-on-error cosmic_levity_paper.tex`,
    { cwd: ROOT, stdio: "pipe" }
  );
}
const pdfPath = path.join(ROOT, "cosmic_levity_paper.pdf");
const stat = fs.statSync(pdfPath);
console.log(`Compiled PDF successfully: ${pdfPath} (${(stat.size / 1e6).toFixed(2)} MB)`);
