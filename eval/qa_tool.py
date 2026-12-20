"""Local stand-in for the MCP drill-down tools during QA (needs eval/qa_build.py output).

  python eval/qa_tool.py <name> range START_SEC END_SEC   -> like get_transcript_range
  python eval/qa_tool.py <name> search "QUERY"            -> like search_transcript (top 6)

Search embeds only the query here (multilingual-e5-small on CPU); sentence embeddings were
precomputed on Colab.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import condense  # noqa: E402

QA = ROOT / "eval" / "out" / "qa"
name, cmd = sys.argv[1], sys.argv[2]
segments = json.loads((QA / f"{name}.segments.json").read_text(encoding="utf-8"))
if cmd == "range":
    print(condense.transcript_range(segments, float(sys.argv[3]), float(sys.argv[4])))
else:
    sents = condense.sentences(segments)
    print("\n\n".join(condense.search(sents, np.load(QA / f"{name}.emb.npy"), sys.argv[3])))
