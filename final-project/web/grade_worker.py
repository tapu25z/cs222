"""Grade answers with the benchmark's own grader, one JSON request on stdin.

``grade`` bounds slow SymPy calls with SIGALRM, which only works in a main
thread, so the web server runs it here in a separate process.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_ollama_benchmark import grade  # noqa: E402

request = json.load(sys.stdin)
verdicts = [grade(p, request["item"]) for p in request["predictions"]]
print(json.dumps(verdicts))
