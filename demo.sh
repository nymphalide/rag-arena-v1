#!/bin/bash
# ==============================================================================
# demo.sh — driver pentru înregistrarea demo-ului de licență (Antonia Goagă)
# ==============================================================================
# Rulează din fereastra MSYS B (driver). Sesiunea tmux "demo" din fereastra A
# este cea înregistrată de OBS.
#
# Ce face:
#   1. Curăță pane.log și pornește tmux pipe-pane.
#   2. Trimite comenzi în sesiunea tmux, așteaptă completion via prompt-count.
#   3. După fiecare query, extrage workflow_id din pane.log.
#   4. Interpolează workflow_id-urile în `search compare` și `search generate`.
#   5. Loghează timpi în timing.log pentru calibrare post-procesare.
#   6. Notifică pe MessageBox la final.
#
# Prereqs (o singură dată, ÎNAINTE de a rula scriptul):
#   - În fereastra A: `tmux new -s demo`
#   - În pane-ul tmux: `cd /c/Users/a/Desktop/cod_rutier_llm-diploma/code`
#   - În pane-ul tmux: `clear` (pornim de la ecran gol în înregistrare)
#   - Docker Compose stack UP.
#   - OBS oprit deocamdată (îl pornești DUPĂ ce faci un dry-run reușit).
# ==============================================================================

set -u

SESSION="demo"
CODEDIR="/c/Users/a/Desktop/cod_rutier_llm-diploma/code"
PANE_LOG="$CODEDIR/pane.log"
TIMING_LOG="$CODEDIR/timing.log"

# Query-ul demo. Formal, verificat pe toate rețetele candidate.
QUERY='Când poate poliția rutieră să ceară desființarea de amenajări rutiere?'

# Cache keys per profil (verificate din stats):
CK_GENERIC="6499a0f2b28f"      # generic_dense + bm25
CK_LATECHUNK="5ffa59bf477a"    # late_chunking_bge_m3 + bm25
CK_COLBERT="08849bf5a8dd"      # colbert

# ------------------------------------------------------------------------------
# Preflight
# ------------------------------------------------------------------------------

if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[driver] ERROR: sesiunea tmux '$SESSION' nu există."
    echo "[driver] În fereastra A rulează: tmux new -s $SESSION"
    exit 1
fi

if [ ! -d "$CODEDIR" ]; then
    echo "[driver] ERROR: $CODEDIR nu există."
    exit 1
fi

# ------------------------------------------------------------------------------
# Init: curăță logs, pornește pipe-pane
# ------------------------------------------------------------------------------

# Închide orice pipe-pane anterior (nu dă eroare dacă nu exista)
tmux pipe-pane -t "$SESSION" 2>/dev/null || true

# Truncate
: > "$PANE_LOG"
: > "$TIMING_LOG"

# Pornește pipe-pane fresh
tmux pipe-pane -t "$SESSION" "cat >> $PANE_LOG"

# Preflight: curăță orice stare reziduală din bash-ul din pane.
# C-c întrerupe orice program rulat. C-u șterge line-ul curent din readline
# (elimină comenzi parțial-compuse din arrow-key navigation anterioară).
# Enter forțează un prompt proaspăt, ca baseline curat.
tmux send-keys -t "$SESSION" C-c
sleep 0.3
tmux send-keys -t "$SESSION" C-u
sleep 0.3
tmux send-keys -t "$SESSION" Enter
sleep 1

# Dăm tmux o clipă să înceapă să scrie (primul prompt după pornire pipe)
sleep 1

echo "[driver] pane.log truncat, pipe-pane pornit. Începem în 3s..."
sleep 3

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

# Numără aparițiile sentinel-ului pe linie proprie în pane.log.
# Sentinel-ul apare de 2 ori per comandă: o dată în ecou-ul tastării (dar
# pe aceeași linie cu restul comenzii, deci NU match cu anchor ^...$),
# și o dată în output-ul echo-ului la final (match, singură linie).
# În practică deci verificăm: count crește cu 1 per comandă completă.
count_sentinel() {
    local n=0
    if [ -f "$PANE_LOG" ]; then
        n=$(grep -c "^$1\$" "$PANE_LOG" 2>/dev/null || true)
        [ -z "$n" ] && n=0
    fi
    echo "$n"
}

# Trimite comandă în pane cu sentinel append-uit, așteaptă până sentinel-ul
# apare în output. Sentinel = __DONE_${label}__ printat de un echo la sfârșit.
# Foloseim ';' nu '&&': dacă comanda eșuează, echo-ul tot rulează, driver-ul
# continuă — vezi eroarea în pane.log în loc să se blocheze.
# Args: $1 = label (pt timing + sentinel), $2 = command string
send_and_wait() {
    local label="$1"
    local cmd="$2"
    local sentinel="__DONE_${label}__"
    local before
    before=$(count_sentinel "$sentinel")
    local start=$(date +%s)

    echo "[driver] $label..."
    tmux send-keys -t "$SESSION" "$cmd; echo $sentinel" Enter

    # Poll: așteptăm ca sentinel-ul să apară pe linie proprie (echo output)
    while [ "$(count_sentinel "$sentinel")" -le "$before" ]; do
        sleep 0.5
    done

    # Un tick extra pt flush pipe-pane
    sleep 1

    local end=$(date +%s)
    local elapsed=$((end - start))
    printf '%s\t%ds\n' "$label" "$elapsed" >> "$TIMING_LOG"
    echo "[driver] $label done (${elapsed}s)"

    # Dwell pentru înregistrare — dă timp privitorului să citească output-ul
    sleep 2
}

# Extrage ULTIMUL workflow_id din pane.log; warn dacă e gol
latest_wfid() {
    local wf
    wf=$(grep 'workflow_id:' "$PANE_LOG" | tail -n 1 | awk '{print $2}')
    if [ -z "$wf" ]; then
        echo "[driver] WARN: workflow_id extraction returned empty!" >&2
    fi
    echo "$wf"
}

# ------------------------------------------------------------------------------
# Demo sequence
# ------------------------------------------------------------------------------

# --- Setup shots ---
send_and_wait "stats" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main system stats"

send_and_wait "recipes" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search list-recipes"

# --- 7 diverse retrieval strategies (all non-reranked → uniform for compare) ---

send_and_wait "q_bm25" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe sparse_bm25 --cache-key $CK_GENERIC --set retriever.top_k=3"
WF_BM25=$(latest_wfid)
echo "[driver]   WF_BM25=$WF_BM25"

send_and_wait "q_dense" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe dense_late_chunking_bge --cache-key $CK_LATECHUNK --set retriever.top_k=3"
WF_DENSE=$(latest_wfid)
echo "[driver]   WF_DENSE=$WF_DENSE"

send_and_wait "q_colbert" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe multivector_colbert --cache-key $CK_COLBERT --set retriever.top_k=3"
WF_COLBERT=$(latest_wfid)
echo "[driver]   WF_COLBERT=$WF_COLBERT"

send_and_wait "q_quote" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe quote_dense_late_chunking_bge --cache-key $CK_LATECHUNK --set retriever.top_k=3"
WF_QUOTE=$(latest_wfid)
echo "[driver]   WF_QUOTE=$WF_QUOTE"

send_and_wait "q_nhrrf" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe native_hybrid_rrf --cache-key $CK_LATECHUNK --set retriever.top_k=3"
WF_NHRRF=$(latest_wfid)
echo "[driver]   WF_NHRRF=$WF_NHRRF"

send_and_wait "q_nhdbsf" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe native_hybrid_dbsf --cache-key $CK_LATECHUNK --set retriever.top_k=3"
WF_NHDBSF=$(latest_wfid)
echo "[driver]   WF_NHDBSF=$WF_NHDBSF"

send_and_wait "q_appfusion" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe hybrid_rrf_dense_and_sparse --cache-key $CK_LATECHUNK --set retriever.top_k=3"
WF_APPFUSION=$(latest_wfid)
echo "[driver]   WF_APPFUSION=$WF_APPFUSION"

# --- Compare all 7 (uniform: no reranker) ---
send_and_wait "compare" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search compare $WF_BM25 $WF_DENSE $WF_COLBERT $WF_QUOTE $WF_NHRRF $WF_NHDBSF $WF_APPFUSION"

# --- BONUS: same dense recipe + reranker — visually striking score compression ---
send_and_wait "q_rerank" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search query \"$QUERY\" --recipe dense_late_chunking_bge --cache-key $CK_LATECHUNK --set retriever.top_k=3 --rerank-with bge_reranker_v2_m3"
WF_RERANK=$(latest_wfid)
echo "[driver]   WF_RERANK=$WF_RERANK"

# --- End-to-end generation cu LLM (deterministic) ---
send_and_wait "generate" \
    "docker compose exec python-rag-service python -m rag_backend_cli.main search generate $WF_RERANK --generator llama3_1_8b_ollama_deterministic"

# ------------------------------------------------------------------------------
# Cleanup + notify
# ------------------------------------------------------------------------------

# Închide pipe-pane (opțional; sesiunea rămâne validă)
tmux pipe-pane -t "$SESSION" 2>/dev/null || true

echo "[driver] ========== TIMING SUMMARY =========="
cat "$TIMING_LOG"
echo "[driver] ====================================="
echo "[driver] Demo done. Stop OBS acum."

powershell.exe -c "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('Demo done - stop OBS')" &
