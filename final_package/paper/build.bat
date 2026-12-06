@echo off
rem Build main.tex. Uses _preview\neurips_2026.sty (stand-in) unless the official neurips_2026.sty is placed next to main.tex.
cd /d "%~dp0"
set B=%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64
set TEXINPUTS=.;_preview;
set BIBINPUTS=..;.
"%B%\pdflatex.exe" -interaction=nonstopmode -output-directory=_preview main.tex >nul
pushd _preview & "%B%\bibtex.exe" main & popd
"%B%\pdflatex.exe" -interaction=nonstopmode -output-directory=_preview main.tex >nul
"%B%\pdflatex.exe" -interaction=nonstopmode -output-directory=_preview main.tex | findstr /c:"Output written"
