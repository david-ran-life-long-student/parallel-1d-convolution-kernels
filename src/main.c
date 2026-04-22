#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "conv_1d.h"

// Flush cache by allocating and modifying a large arbitrary array.
void flush_cache() {
    // 64MB is generally larger than typical CPU L3 caches
    const int flush_size = 16 * 1024 * 1024;
    float* dummy = (float*)malloc(flush_size * sizeof(float));
    if (!dummy) return;

    float sum = 0.0f;
    #pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < flush_size; i++) {
        dummy[i] = (float)i * 0.001f;
        sum += dummy[i];
    }
    
    // Print to stderr to avoid dead code elimination on the flush logic
    fprintf(stderr, "Cache flush dummy sum: %f\n", sum);
    free(dummy);
}

int main(int argc, char* argv[]) {
    int n = -1;
    const char* kernel_name = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--size") == 0) {
            if (i + 1 < argc) {
                n = atoi(argv[++i]);
            }
        } else if (strcmp(argv[i], "-k") == 0 || strcmp(argv[i], "--kernel") == 0) {
            if (i + 1 < argc) {
                kernel_name = argv[++i];
            }
        }
    }

    if (n <= 0 || kernel_name == NULL) {
        fprintf(stderr, "Usage: %s -n <size> -k <kernel_name>\n", argv[0]);
        fprintf(stderr, "Options:\n");
        fprintf(stderr, "  -n, --size    Array size (positive integer)\n");
        fprintf(stderr, "  -k, --kernel  Kernel to run (naive, shift, tiled, karatsuba)\n");
        return 1;
    }

    float* a = (float*)malloc(n * sizeof(float));
    float* b = (float*)malloc(n * sizeof(float));
    float* c = (float*)malloc((2 * n - 1) * sizeof(float));

    if (!a || !b || !c) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        if (a) free(a);
        if (b) free(b);
        if (c) free(c);
        return 1;
    }

    // Initialize arrays
    unsigned int seed = 42;
    for (int i = 0; i < n; i++) {
        a[i] = (float)(rand_r(&seed) % 100) / 100.0f;
        b[i] = (float)(rand_r(&seed) % 100) / 100.0f;
    }

    // Flush cache after initialization to ensure test data is pushed out of cache
    flush_cache();

    double start_time = 0.0;
    double end_time = 0.0;

    // Execute the selected kernel and time only the execution
    if (strcmp(kernel_name, "naive") == 0) {
        start_time = omp_get_wtime();
        conv_1d_naive(a, b, c, n);
        end_time = omp_get_wtime();
    } else if (strcmp(kernel_name, "shift") == 0) {
        start_time = omp_get_wtime();
        conv_1d_loop_shift(a, b, c, n);
        end_time = omp_get_wtime();
    } else if (strcmp(kernel_name, "tiled") == 0) {
        start_time = omp_get_wtime();
        conv_1d_loop_shift_tiled(a, b, c, n);
        end_time = omp_get_wtime();
    } else if (strcmp(kernel_name, "karatsuba") == 0) {
        start_time = omp_get_wtime();
        conv_1d_karatsuba(a, b, c, n);
        end_time = omp_get_wtime();
    } else {
        fprintf(stderr, "Error: unknown kernel '%s'.\n", kernel_name);
        free(a); free(b); free(c);
        return 1;
    }

    // Sum the result array into a single value
    float sum_c = 0.0f;
    for (int i = 0; i < 2 * n - 1; i++) {
        sum_c += c[i];
    }
    // Output the sum to stderr to prevent dead code elimination of the kernel execution
    fprintf(stderr, "Result sum: %f\n", sum_c);

    // Output the execution time in seconds to stdout
    printf("%f\n", end_time - start_time);

    free(a);
    free(b);
    free(c);

    return 0;
}
