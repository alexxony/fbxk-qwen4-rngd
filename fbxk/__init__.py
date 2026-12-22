"""fbxk: our own package + runner + server for the Qwen4-35B-A3B engine on 2 RNGD chips (TASK-112). Not fxbX.

Modules: engine_host (engine + scheduler on the main thread, request inbox), scheduler (cancel as a subclass of the unchanged
s2_scheduler.S2Scheduler), openai_api (OpenAI-style HTTP + SSE on helper threads), backends (T109r engine build through bench/serve_bench.py, text
codec), package (FXB_EX-format package build / verify / extract), cli (`python -m fbxk serve | pack | verify | extract`).
"""
__version__ = "0.1.0"
