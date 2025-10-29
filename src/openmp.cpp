//
// Created by Yang Yufan on 2023/10/07.
// Email: yufanyang1@link.cuhk.edu.cn
//
// OpenMp + SIMD + Reordering Matrix Multiplication
//scan

#include <immintrin.h>
#include <omp.h> 
#include <stdexcept>
#include <chrono>
#include "matrix.hpp"

Matrix matrix_multiply_openmp(const Matrix& matrix1, const Matrix& matrix2) {
    if (matrix1.getCols() != matrix2.getRows()) {
        throw std::invalid_argument(
            "Matrix dimensions are not compatible for multiplication.");
    }

    size_t M = matrix1.getRows(), K = matrix1.getCols(), N = matrix2.getCols();

    Matrix result(M, N);

    // 优化策略：分块矩阵乘法 + i-k-j循环顺序 + SIMD向量化 + OpenMP并行
    const size_t BLOCK = 32;
    
    // 并行化外层块循环 - 不同行之间没有数据依赖
    #pragma omp parallel for schedule(dynamic)
    for (size_t ii = 0; ii < M; ii += BLOCK) {
        size_t i_end = (ii + BLOCK < M) ? ii + BLOCK : M;
        
        for (size_t kk = 0; kk < K; kk += BLOCK) {
            size_t k_end = (kk + BLOCK < K) ? kk + BLOCK : K;
            
            for (size_t jj = 0; jj < N; jj += BLOCK) {
                size_t j_end = (jj + BLOCK < N) ? jj + BLOCK : N;
                
                // 块内计算 - i-k-j顺序 + SIMD
                for (size_t i = ii; i < i_end; ++i) {
                    int* result_row = result[i];
                    const int* a_row = matrix1[i];
                    
                    for (size_t k = kk; k < k_end; ++k) {
                        int a_ik = a_row[k];
                        const int* b_row = matrix2[k];
                        
                        // 使用AVX2 SIMD处理8个int
                        __m256i a_vec = _mm256_set1_epi32(a_ik);
                        
                        size_t j = jj;
                        // 向量化处理：每次处理8个元素
                        for (; j + 8 <= j_end; j += 8) {
                            __m256i b_vec = _mm256_loadu_si256((__m256i*)&b_row[j]);
                            __m256i result_vec = _mm256_loadu_si256((__m256i*)&result_row[j]);
                            __m256i prod = _mm256_mullo_epi32(a_vec, b_vec);
                            result_vec = _mm256_add_epi32(result_vec, prod);
                            _mm256_storeu_si256((__m256i*)&result_row[j], result_vec);
                        }
                        
                        // 处理剩余元素
                        for (; j < j_end; ++j) {
                            result_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }

    return result;
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 5) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable thread_num"
            "/path/to/matrix1 /path/to/matrix2 /path/to/multiply_result\n");
    }

    int thread_num = atoi(argv[1]);
    omp_set_num_threads(thread_num);

    const std::string matrix1_path = argv[2];

    const std::string matrix2_path = argv[3];

    const std::string result_path = argv[4];

    Matrix matrix1 = Matrix::loadFromFile(matrix1_path);

    Matrix matrix2 = Matrix::loadFromFile(matrix2_path);

    auto start_time = std::chrono::high_resolution_clock::now();

    Matrix result = matrix_multiply_openmp(matrix1, matrix2);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    result.saveToFile(result_path);

    std::cout << "Output file to: " << result_path << std::endl;

    std::cout << "Multiplication Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;

    return 0;
}