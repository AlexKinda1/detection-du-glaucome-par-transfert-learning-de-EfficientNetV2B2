PYTHON=python
VENV=.venv

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)\Scripts\activate && pip install -r requirements.txt

train:
	$(VENV)\Scripts\activate && python scripts/train_pipeline.py

inference:
	$(VENV)\Scripts\activate && python scripts/inference.py

test:
	$(VENV)\Scripts\activate && pytest -q

lint:
	$(VENV)\Scripts\activate && flake8 src tests

serve:
	$(VENV)\Scripts\activate && uvicorn deploy.app:app --reload
