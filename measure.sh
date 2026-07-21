#!/bin/bash
set -euo pipefail

SESSION="demo"
LOGDIR="/c/Users/a/Desktop/cod_rutier_llm-diploma/code"
PANE_LOG="$LOGDIR/pane.log"
TIMING_LOG="$LOGDIR/timing.log"

# Truncate previous logs
: > "$PANE_LOG"
: > "$TIMING_LOG"

# Start piping ALL pane output to a file (tmux-native, no polling weirdness)
tmux pipe-pane -t "$SESSION" "cat >> $PANE_LOG"

paste_and_run() {
    local label="$1"
    local cmd="$2"
    local start end elapsed
    start=$(date +%s)
    echo "=== [$label] start $(date +%H:%M:%S) ===" >> "$PANE_LOG"
    tmux send-keys -t "$SESSION" "$cmd" Enter
    # Wait until pane is idle again (bash prompt back)
    while ! tmux display-message -t "$SESSION" -p '#{pane_current_command}' | grep -q '^bash'; do
        sleep 1
    done
    end=$(date +%s)
    elapsed=$((end - start))
    echo "=== [$label] end $(date +%H:%M:%S) elapsed=${elapsed}s ===" >> "$PANE_LOG"
    printf '%s\t%ds\t%s\n' "$label" "$elapsed" "$cmd" >> "$TIMING_LOG"
    sleep 2  # small dwell to help pane_current_command settle
}

# Warm up + sanity
paste_and_run "cd"      'cd /c/Users/a/Desktop/cod_rutier_llm-diploma/code'
paste_and_run "clear"   'clear'

# The candidate demo commands (in the order they'd appear in the recording)
paste_and_run "stats"   'docker compose exec python-rag-service python -m rag_backend_cli.main system stats'

paste_and_run "recipes" 'docker compose exec python-rag-service python -m rag_backend_cli.main search list-recipes'

paste_and_run "q_bm25"  'docker compose exec python-rag-service python -m rag_backend_cli.main search query "Cum scot mașina din evidență dacă vreau s-o las pe butuci?" --recipe sparse_bm25 --cache-key 6499a0f2b28f'

paste_and_run "q_dense" 'docker compose exec python-rag-service python -m rag_backend_cli.main search query "Cum scot mașina din evidență dacă vreau s-o las pe butuci?" --recipe dense_late_chunking_bge --cache-key 5ffa59bf477a'

paste_and_run "q_rerank" 'docker compose exec python-rag-service python -m rag_backend_cli.main search query "Cum scot mașina din evidență dacă vreau s-o las pe butuci?" --recipe dense_late_chunking_bge --cache-key 5ffa59bf477a --rerank-with bge_reranker_v2_m3'

# search compare needs workflow_ids — we CANNOT run it in the measurement pass
# because we don't have the IDs yet. But we'll capture them from pane.log
# and I'll fill in the real command for the final take.

# Optional end-to-end generation (may or may not survive time budget)
# Same problem — needs workflow_id from q_rerank. Skip for now.

powershell.exe -c "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('Measurement done. Send Claude timing.log and pane.log.')"