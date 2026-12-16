#!/usr/bin/env bash
# Run the research loop once and snapshot everything it produced into one dated folder.
#
#   research/run_loop.sh <name> [queries.yaml] [seeds.yaml] [top_n]
#
# Examples:
#   research/run_loop.sh attack
#   research/run_loop.sh defense research/config/research_queries_defense.yaml research/config/seed_papers_defense.yaml
#
# Results land in research/data/runs/<YYYY-MM-DD>-<name>/ :
#   ranked/      reading lists (ingest + citation expansion)
#   drafts/      machine-generated draft notes (auto_note.py) + YOLO26_flagged.md
#   normalized/  the deduplicated candidate records (JSONL)
#   loop.log     full log
# Keys/email come from ~/.config/research-loop/env (outside git).
set -u
cd "$(dirname "$0")/.."
NAME="${1:?usage: research/run_loop.sh <name> [queries.yaml] [seeds.yaml] [top_n]}"
QUERIES="${2:-research/config/research_queries.yaml}"
SEEDS="${3:-research/config/seed_papers.yaml}"
TOPN="${4:-40}"
RUN="research/data/runs/$(date +%F)-${NAME}"
PY=./.venv/bin/python

# The pipeline writes to fixed paths (research/data/normalized, research/data/ranked),
# so two runs at once would overwrite each other.
if pgrep -f "research/scripts/(ingest_papers|expand_citations|auto_note)\.py" >/dev/null; then
  echo "Another research loop is still running; wait for it to finish." >&2
  exit 1
fi

mkdir -p "$RUN"
exec > >(tee -a "$RUN/loop.log") 2>&1
set -a; . "$HOME/.config/research-loop/env"; set +a
echo "== $(date -Is) start '$NAME' | queries=$QUERIES seeds=$SEEDS top_n=$TOPN"
echo "   keys: openalex=${OPENALEX_API_KEY:+yes} semantic_scholar=${SEMANTIC_SCHOLAR_API_KEY:+yes} email=${CONTACT_EMAIL:+yes}"
cp "$QUERIES" "$SEEDS" "$RUN/"

rm -rf research/data/normalized
echo "== $(date -Is) 1/3 ingest";    $PY research/scripts/ingest_papers.py --config "$QUERIES"; echo "ingest exit $?"
echo "== $(date -Is) 2/3 citations"; $PY research/scripts/expand_citations.py --config "$QUERIES" --seeds "$SEEDS"; echo "citations exit $?"
echo "== $(date -Is) 3/3 auto_note"; $PY research/scripts/auto_note.py --top-n "$TOPN" --drafts-dir "$RUN/drafts"; echo "auto_note exit $?"

mkdir -p "$RUN/ranked" "$RUN/normalized"
cp research/data/ranked/ranked_reading_list.md research/data/ranked/citation_ranked_reading_list.md "$RUN/ranked/" 2>/dev/null
cp research/data/normalized/*.jsonl "$RUN/normalized/" 2>/dev/null
for s in openalex semanticscholar arxiv; do
  echo "   $s: $(ls research/data/raw/$s 2>/dev/null | grep -vc error) ok, $(ls research/data/raw/$s 2>/dev/null | grep -c error) errors"
done
echo "== $(date -Is) done -> $RUN"
