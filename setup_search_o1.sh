#!/bin/bash
# Only needed OUTSIDE the cluster (on the cluster the jobs use the existing Search-o1 clone, see jobs/config.sh).
# Fetches the original Search-o1 code (MIT licence, https://github.com/sunnynexus/Search-o1) into
# third_party/Search-o1. Our scripts import its prompts.py, evaluate.py and bing_search.py (+ utils/, lcb_runner/).
set -e
cd "$(dirname "$0")"
mkdir -p third_party
[ -d third_party/Search-o1 ] || git clone https://github.com/sunnynexus/Search-o1 third_party/Search-o1
git -C third_party/Search-o1 checkout c76a700fb2a948039ada577c03b3be958aa57282   # upstream main on 13 Dec 2026
echo "OK. Use it with:  export SEARCH_O1_SCRIPTS=$PWD/third_party/Search-o1/scripts"
