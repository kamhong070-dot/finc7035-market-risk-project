.PHONY: all analysis backtests clean

all: analysis backtests

analysis:
	python src/analysis.py

backtests:
	python src/backtests.py

clean:
	rm -rf src/__pycache__ .ipynb_checkpoints
