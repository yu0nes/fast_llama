CC      = gcc
CFLAGS  = -march=native -mtune=native -O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -pthread -D_GNU_SOURCE -g
LIBS    = -lopenblas -lm -pthread
ROOT    = ..
LLAMA_DIR = $(ROOT)/llama.cpp

all: fast_server

fast_server: fast_server.c $(ROOT)/fast_llama.h $(ROOT)/nn.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

# Optional: build llama.cpp's server (needed for the llama.cpp toggle)
llama-server:
	cmake --build $(LLAMA_DIR)/build --target llama-server -j

run: fast_server
	python3 gateway.py

clean:
	rm -f fast_server

.PHONY: all run clean llama-server
