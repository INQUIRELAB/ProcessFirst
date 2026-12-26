#!/usr/bin/env bash
# Probe reachability of the authoritative model and dataset sources.
set -u
urls=(
  "https://huggingface.co/api/models/Qwen/Qwen3.5-9B"
  "https://huggingface.co/api/models/Qwen/Qwen3.5-27B"
  "https://api.figshare.com/v2/articles/9722159"
  "https://api.figshare.com/v2/articles/30423274"
  "https://zenodo.org/api/records/6383380"
  "https://janaf.nist.gov/"
  "https://api.materialsproject.org/heartbeat"
  "https://api.github.com/repos/slee-lab/solid-state-recipes-with-impurity"
  "https://api.github.com/repos/lbnlp/MatBERT"
  "https://api.github.com/repos/CederGroupHub/MatBERT-synthesis-classifier"
)
for u in "${urls[@]}"; do
  echo "== $u"
  code=$(curl -sS -L -m 30 -o /tmp/probe.out -w '%{http_code}' "$u")
  echo "HTTP $code"
  head -c 700 /tmp/probe.out
  echo
done
