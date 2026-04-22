CC = gcc
FLAGS = -O2 -Wextra

all: harness

harness: conv-omp src/main.c
	$(CC) -o build/harness src/main.c build/conv_1d.o $(FLAGS) -fopenmp

conv-omp: dir-structure src/conv_1d.c
	$(CC) -c -o build/conv_1d.o src/conv_1d.c $(FLAGS) -fopenmp

conv-single: dir-structure src/conv_1d.c
	$(CC) -c -o build/conv_1d_single.o src/conv_1d.c $(FLAGS)

dir-structure:
	mkdir -p build

clean:
	rm -rf build
