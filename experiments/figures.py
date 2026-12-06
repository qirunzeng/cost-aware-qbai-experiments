"""Shared PGFPlots style and standalone PDF compilation."""

from pathlib import Path
import shutil
import subprocess
import tempfile


SERIES = {
    "weak": ("qbaiBlue", "triangle*", "Weak"),
    "strong": ("qbaiPurple", "diamond*", "Strong"),
    "weak+strong": ("qbaiOrange", "*", "Weak+strong"),
}


def compile_figure(tex_path, pdf_path):
    wrapper = r"""\documentclass[border=3pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots,fillbetween}
\pgfplotsset{compat=1.18}
\begin{document}
\setlength{\linewidth}{6.75in}%
\input{figure.tex}
\end{document}
"""
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        (build / "preview.tex").write_text(wrapper, encoding="utf-8")
        shutil.copyfile(tex_path, build / "figure.tex")
        for _ in range(2):
            result = subprocess.run(
                ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "preview.tex"],
                cwd=build, capture_output=True, text=True,
            )
            if result.returncode:
                raise RuntimeError(result.stdout[-4000:] + result.stderr)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(build / "preview.pdf", pdf_path)
