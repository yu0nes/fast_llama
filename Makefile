CC      = gcc
CFLAGS  = -march=native -mtune=native -O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -pthread -D_GNU_SOURCE -g
LIBS    = -lopenblas -lm -pthread

all: fast_llama

fast_llama: fast_llama.c fast_llama.h nn.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

test: tests/test_nn
	./tests/test_nn

test-double: tests/test_nn_double
	./tests/test_nn_double

tests/test_nn: tests/test_nn.c nn.h
	$(CC) -O0 -g -Wall -Wextra -pthread -D_GNU_SOURCE -fsanitize=address,undefined $< -o $@ $(LIBS)

tests/test_nn_double: tests/test_nn.c nn.h
	$(CC) -DNN_DOUBLE -O0 -g -Wall -Wextra -pthread -D_GNU_SOURCE -fsanitize=address,undefined $< -o $@ $(LIBS)

test-fast-llama: tests/test_fast_llama
	./tests/test_fast_llama

tests/test_fast_llama: tests/test_fast_llama.c fast_llama.h nn.h
	$(CC) -march=native -O2 -g -Wall -Wextra -pthread -D_GNU_SOURCE -fsanitize=address,undefined $< -o $@ $(LIBS)

compare-llama: fast_llama
	./bench/compare_llama.sh

chat-fast: fast_llama
	./fast_llama -m models/Qwen4-35B-A3B-Q4_K_M.gguf -i -t 8 -c 4096 --temp 0

chat-llama:
	./llama.cpp/build/bin/llama-cli -m models/Qwen4-35B-A3B-Q4_K_M.gguf -t 8 -c 4096 -ngl 0 --temp 0 --reasoning off --show-timings

clean:
	rm -f fast_llama tests/test_nn tests/test_nn_double tests/test_fast_llama *.o

.PHONY: all test test-double test-fast-llama compare-llama chat-fast chat-llama clean
