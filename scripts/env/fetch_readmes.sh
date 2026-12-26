#!/usr/bin/env bash
set -u
mkdir -p /tmp/readmes
for r in lbnlp/MatBERT CederGroupHub/MatBERT-synthesis-classifier slee-lab/solid-state-recipes-with-impurity CederGroupHub/synthesis-action-retriever; do
  f="/tmp/readmes/$(echo "$r" | tr '/' '_').md"
  curl -sS -L -m 30 "https://raw.githubusercontent.com/$r/HEAD/README.md" -o "$f"
  echo "=================== $r"
  cat "$f"
  echo
  curl -sS -m 30 "https://api.github.com/repos/$r/contents" | python3 -c "import json,sys; d=json.load(sys.stdin); print([x['name'] for x in d] if isinstance(d,list) else d)"
done
echo "=================== JANAF index"
curl -sS -m 30 https://janaf.nist.gov/ | grep -o 'value="[^"]*"[^<]*' | head -40
curl -sS -m 30 https://api.zenodo.org/records/6383380 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print([(f['key'],f['size']) for f in d.get('files',[])]); print(d['metadata'].get('license'))"
curl -sS -m 30 https://zenodo.org/api/records/6383380 | python3 -c "import json,sys; d=json.load(sys.stdin); print([(f['key'],f['size'],f.get('checksum')) for f in d.get('files',[])]); print(d['metadata'].get('license'))"
for a in 9722159 30423274; do
  curl -sS -m 30 https://api.figshare.com/v2/articles/$a | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['title'], d.get('license'), d.get('version'), d.get('published_date'))"
done
