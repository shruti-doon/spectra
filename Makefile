# ScreenDreamer-Lite — common commands. Override e.g. `make experiments ENC=hash SEEDS="[0,1,2]"`.
PY      ?= .venv/bin/python
ENC     ?= clip
SEEDS   ?= [0,1,2,3,4]
export HF_HOME ?= $(CURDIR)/.hf_cache
export MLFLOW_DISABLE_AGENT_HINT = 1

.PHONY: setup test data cache cache-all train export experiments serve demo mlflow docker clean

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) --index-url https://download.pytorch.org/whl/cpu torch torchvision
	uv pip install --python $(PY) -e ".[encoders,data,track,deploy,dev]"

test:
	$(PY) -m pytest

data:            ## synthetic phone+web episodes (data/synth)
	$(PY) -m sdlite.main cmd=generate

cache:           ## encode once -> cache/synth_$(ENC)
	$(PY) -m sdlite.main cmd=cache encoder=$(ENC)

cache-all:
	for e in hash clip siglip; do $(PY) -m sdlite.main cmd=cache encoder=$$e; done

train:           ## policy + world model + value head -> artifacts/synth_$(ENC)
	$(PY) -m sdlite.main cmd=train encoder=$(ENC)

export:          ## ONNX + int8 + latency benchmark -> results/synth_$(ENC)/deployment.md
	$(PY) -m sdlite.main cmd=export encoder=$(ENC)

experiments:     ## all 7 experiments x seeds -> results/synth_$(ENC)/exp*.md
	$(PY) -m sdlite.main cmd=experiment encoder=$(ENC) model=small train=sweep seeds='$(SEEDS)'

serve:
	SDLITE_BUNDLE=artifacts/synth_$(ENC) SDLITE_ONNX=artifacts/synth_$(ENC)/policy.int8.onnx \
	$(PY) -m uvicorn sdlite.serve.api:app --host 127.0.0.1 --port 8000

demo:
	$(PY) -m sdlite.serve.demo --bundle artifacts/synth_$(ENC) --data data/synth --cache cache/synth_$(ENC)

mlflow:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

docker:
	docker build -t screendreamer-lite --build-arg BUNDLE=artifacts/synth_$(ENC) .

clean:
	rm -rf outputs multirun .pytest_cache
