#!/bin/zsh
# 从 Finder 双击选择照片，也可以在终端传入文件或文件夹。
set -eu
cd "$(dirname "$0")"
if [[ -x ".venv/bin/python" ]]; then
    interpreter="$PWD/.venv/bin/python"
else
    interpreter=python3
fi
if [[ ! -f reference/data/weights/css.safetensors || ! -f reference/data/weights/sd3.safetensors ]]; then
    echo '未找到图像编码器。请先按 README.md 中预测新照片的说明准备环境与权重。'
    exit 1
fi
if (( $# == 0 )); then
    photos=$(osascript <<'APPLESCRIPT'
try
    set chosenFiles to choose file with prompt "选择一张或多张土壤照片" of type {"public.image"} with multiple selections allowed
    set paths to {}
    repeat with aFile in chosenFiles
        set end of paths to POSIX path of aFile
    end repeat
    set AppleScript's text item delimiters to linefeed
    return paths as text
on error number -128
    return ""
end try
APPLESCRIPT
)
    if [[ -z "$photos" ]]; then
        echo '已取消选择。'
        exit 0
    fi
    set -- "${(@f)photos}"
fi
mkdir -p work
target="$PWD/work/新照片预测_$(date '+%Y%m%d_%H%M%S')_$$.csv"
"$interpreter" code/predict.py --save "$target" -- "$@"
printf '\n五类分数已写入 %s\n' "$target"

