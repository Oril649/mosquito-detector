PY = .venv/bin/python
export OMP_NUM_THREADS = 1

setup:            ## make the Python environment (about 1 GB)
	python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
test:             ## run all tests
	$(PY) -m pytest -q tests
data:             ## download the recordings (can be repeated to continue)
	$(PY) scripts/get_data.py
train:            ## train, then make the 8-bit network and cpp/model_data.h
	$(PY) scripts/train.py
evaluate:         ## measure on the held-out recordings, write results/ and docs/img/
	$(PY) scripts/evaluate.py
demo: build/host  ## run the ESP32 code on a sample sound
	$(PY) scripts/demo.py $(FILE)
build/host: cpp/*.h cpp/host.cpp
	mkdir -p build && c++ -std=c++11 -O2 -Wall -Wextra cpp/host.cpp -o build/host

.PHONY: setup demo test data train evaluate
