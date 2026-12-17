@echo off
setlocal EnableDelayedExpansion
title Push Use As Server to GitHub
cd /d "%~dp0"

where git >nul 2>&1 || (echo Git is not installed or not on PATH. & goto :end)

rem One-time fix: move the updated workflow into place if it is waiting here
if exist "build.yml.fixed" (
    move /y "build.yml.fixed" ".github\workflows\build.yml" >nul && echo Updated .github\workflows\build.yml
)

echo.
echo ==== Changes to commit ====
git status --short
echo.

rem Stop if a certificate or key file is about to go up
git status --short --untracked-files=all | findstr /i /r "\.pem$ \.key$" >nul && (
    echo A .pem or .key file is in the list above. Do not commit it. Stopping.
    goto :end
)

set "MSG="
set /p "MSG=Commit message (Enter = "Update"): "
if "!MSG!"=="" set "MSG=Update"

set "OK="
set /p "OK=Commit and push everything listed above? (Y/N): "
if /i not "!OK!"=="Y" (echo Cancelled. & goto :end)

git add -A
git commit -m "!MSG!" || echo Nothing new to commit, pushing anything not yet pushed...

echo.
echo ==== Getting the latest from GitHub ====
git pull --rebase || (
    echo.
    echo Pull failed, probably a conflict. Fix it, then run: git rebase --continue
    goto :end
)

echo.
echo ==== Pushing ====
git push || (echo Push failed. & goto :end)
echo Pushed.

echo.
echo ==== Release build (optional) ====
echo Pushing a version tag starts the build for every platform and publishes the release.
set "VER="
set /p "VER=Version to build, e.g. 2.1.2 (Enter = skip): "
if "!VER!"=="" goto :done
if /i "!VER:~0,1!"=="v" set "VER=!VER:~1!"
set "TAG=v!VER!"

git rev-parse -q --verify "refs/tags/!TAG!" >nul
if not errorlevel 1 (
    set "MOVE="
    set /p "MOVE=Tag !TAG! already exists. Move it to this commit and rebuild? (Y/N): "
    if /i not "!MOVE!"=="Y" goto :done
    git tag -d "!TAG!"
    git push origin ":refs/tags/!TAG!"
)
git tag "!TAG!" && git push origin "!TAG!" && echo Tag !TAG! pushed. The build is running in the Actions tab on GitHub.

:done
echo.
echo All done.
:end
echo.
pause
