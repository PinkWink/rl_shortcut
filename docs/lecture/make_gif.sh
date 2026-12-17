#!/usr/bin/env bash
# mp4 from "swingup_play.py --video" -> captioned GIF for a lecture page.
#   docs/lecture/make_gif.sh outputs/sim2real/video/ideal_real.mp4 docs/lecture/l13_real.gif "실물: 흔들기만 하고 세우지 못함"
set -e
FONT=$(fc-match -f '%{file}' NanumGothic:bold)
T=$(mktemp); printf '%s' "$3" > "$T"          # a text file: the caption may contain ':' or ','
VF="fps=12,scale=800:-1:flags=lanczos,drawbox=y=ih-46:w=iw:h=46:color=black@0.55:t=fill,drawtext=fontfile=$FONT:textfile=$T:fontcolor=white:fontsize=24:x=(w-text_w)/2:y=h-35"
ffmpeg -y -loglevel error -i "$1" -vf "$VF,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$2"
rm -f "$T"; ls -la "$2"
