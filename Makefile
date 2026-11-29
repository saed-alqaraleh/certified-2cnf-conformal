PYTHON ?= python

.PHONY: verify replay assets all demo
all: verify replay assets
demo:
	$(PYTHON) scripts/demo.py
verify:
	$(PYTHON) scripts/verify_integrity.py
	$(PYTHON) scripts/audit_privacy.py
	$(PYTHON) scripts/validate_archive.py
	$(PYTHON) scripts/verify_publication_source.py
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -I tests/tree_enumeration.py src/tree.py src/quadratic.py
replay:
	$(PYTHON) scripts/replay_checkpoints.py
	$(PYTHON) scripts/replay_grouped.py
	$(PYTHON) scripts/verify_descriptive.py
assets:
	$(PYTHON) scripts/reproduce_assets.py
	$(PYTHON) scripts/publication_assets.py
	$(PYTHON) scripts/make_overview_tikz.py outputs/overview_geometry
	$(PYTHON) scripts/verify_figure_data.py
	$(PYTHON) scripts/make_fig2_frontier.py figure_data outputs/figures/frontier_article.pdf
	$(PYTHON) scripts/make_fig3_example_cards.py figure_data outputs/figures/example_label_only.pdf
