# All targets run from the repository root. Bedrock targets need AWS credentials
# (AWS_PROFILE=portfolio AWS_REGION=us-west-2 by default).
export AWS_PROFILE ?= portfolio
export AWS_REGION ?= us-west-2
FW_ENVS = langgraph openai-agents crewai
RENDER = ../scripts/excalidraw-render/render.mjs

.PHONY: setup test lint bench-pilot bench report serve repro diagram clean

setup:  ## core env plus one env per framework (their pins conflict)
	uv sync --extra core
	for fw in $(FW_ENVS); do UV_PROJECT_ENVIRONMENT=.venvs/$$fw uv sync --extra $$fw --extra core --no-dev; done

test:   ## offline: unit tests and framework mechanics against the scripted model
	uv run pytest -q

lint:
	uv run ruff check .

bench-pilot:  ## k=1 per cell on Bedrock, then the cost estimate for the full plan
	uv run python bench/run_bench.py --pilot
	uv run python bench/pilot_estimate.py

bench:  ## full plan on Bedrock (resumable; stops before the spend cap), then the report
	uv run python bench/run_bench.py --stop-at 13.0
	$(MAKE) report

report: ## every number in README and UI comes from here
	uv run python bench/archive.py unpack
	uv run python bench/analyze.py
	uv run python bench/render_readme.py
	uv run python bench/build_ui_data.py

serve:
	uv run uvicorn teardown.api:app --port 8012

repro:  ## the minimal reproductions, offline (scripted model) in the matching framework env
	.venvs/langgraph/bin/python repro/langgraph_tool_exception_ends_run.py
	.venvs/langgraph/bin/python repro/langgraph_no_practical_step_limit.py
	.venvs/openai-agents/bin/python repro/openai_agents_tool_error_text.py
	.venvs/openai-agents/bin/python repro/openai_agents_parallel_history_split.py
	.venvs/crewai/bin/python repro/crewai_tool_call_after_final_answer_prompt.py
	.venvs/crewai/bin/python repro/crewai_count_tokens_requests.py
	.venvs/langgraph/bin/python repro/langgraph_tool_docstring_in_description.py
	.venvs/langgraph/bin/python repro/langchain_summarization_keeps_signed_thinking.py

diagram:
	uv run python doc/make_architecture.py
	node $(RENDER) doc/architecture.excalidraw doc/architecture.svg

clean:
	rm -rf .pytest_cache .ruff_cache bench/raw/runs bench/raw/pilot
