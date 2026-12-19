CC      = gcc
CFLAGS  = -march=native -mtune=native -O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -pthread -D_GNU_SOURCE -g
LIBS    = -lopenblas -lm -pthread
RAYLIB  = ./lib/libraylib.a -lpthread -ldl

all: mnist_trainer mnist_tester gui

mnist_trainer: mnist_trainer.c nn.h mnist.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

mnist_tester: mnist_tester.c nn.h mnist.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

gui: gui.c nn.h
	$(CC) $(CFLAGS) $< -o $@ $(RAYLIB) $(LIBS)

test: tests/test_nn
	./tests/test_nn

test-double: tests/test_nn_double
	./tests/test_nn_double

tests/test_nn: tests/test_nn.c nn.h
	$(CC) -O0 -g -Wall -Wextra -pthread -D_GNU_SOURCE -fsanitize=address,undefined $< -o $@ $(LIBS)

tests/test_nn_double: tests/test_nn.c nn.h
	$(CC) -DNN_DOUBLE -O0 -g -Wall -Wextra -pthread -D_GNU_SOURCE -fsanitize=address,undefined $< -o $@ $(LIBS)

bench: bench/bench_nn
	./bench/bench_nn

bench/bench_nn: bench/bench_nn.c nn.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

fast_llama: fast_llama.c fast_llama.h nn.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

test-fast-llama: tests/test_fast_llama
	./tests/test_fast_llama

tests/test_fast_llama: tests/test_fast_llama.c fast_llama.h nn.h
	$(CC) -march=native -O2 -g -Wall -Wextra -pthread -D_GNU_SOURCE -fsanitize=address,undefined $< -o $@ $(LIBS)

compare-llama: fast_llama
	./bench/compare_llama.sh

clean:
	rm -f mnist_trainer mnist_tester gui fast_llama tests/test_nn tests/test_nn_double tests/test_fast_llama bench/bench_nn *.o

.PHONY: all test test-double test-fast-llama bench compare-llama clean
