"use strict";
// Local MathJax SVG bundle: no web requests, external math fonts, or API keys.
window.MathJax = {
  loader: {load: []},
  tex: {
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    // Block runtime content loading and TeX HTML extensions.
    packages: {"[-]": ["require", "autoload", "html", "newcommand", "configmacros"]}
  },
  svg: {fontCache: "local"},
  options: {
    skipHtmlTags: ["script", "noscript", "style", "textarea", "pre", "code"],
    enableMenu: false
  },
  startup: {typeset: false}
};
