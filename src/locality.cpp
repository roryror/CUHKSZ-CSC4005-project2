//
// Created by Yang Yufan on 2023/10/07.
// Email: yufanyang1@link.cuhk.edu.cn
//
// Reordering Matrix Multiplication
//

#include <stdexcept>
#include <chrono>
#include "matrix.hpp"

Matrix matrix_multiply_locality(const Matrix& matrix1, const Matrix& matrix2) {
    if (matrix1.getCols() != matrix2.getRows()) {
        throw std::invalid_argument(
            "Matrix dimensions are not compatible for multiplication.");
    }

    size_t M = matrix1.getRows(), K = matrix1.getCols(), N = matrix2.getCols();

    Matrix result(M, N);

    // 优化策略：分块矩阵乘法 + i-k-j循环顺序 + 指针优化
    const size_t BLOCK = 32;
    
    for (size_t ii = 0; ii < M; ii += BLOCK) {
        size_t i_end = (ii + BLOCK < M) ? ii + BLOCK : M;
        
        for (size_t kk = 0; kk < K; kk += BLOCK) {
            size_t k_end = (kk + BLOCK < K) ? kk + BLOCK : K;
            
            for (size_t jj = 0; jj < N; jj += BLOCK) {
                size_t j_end = (jj + BLOCK < N) ? jj + BLOCK : N;
                
                // 块内计算 - i-k-j顺序
                for (size_t i = ii; i < i_end; ++i) {
                    int* result_row = result[i];
                    const int* a_row = matrix1[i];
                    
                    for (size_t k = kk; k < k_end; ++k) {
                        int a_ik = a_row[k];
                        const int* b_row = matrix2[k];
                        
                        // 内层j循环：使用指针连续访问
                        for (size_t j = jj; j < j_end; ++j) {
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
    if (argc != 4) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable "
            "/path/to/matrix1 /path/to/matrix2 /path/to/multiply_result\n");
    }

    const std::string matrix1_path = argv[1];

    const std::string matrix2_path = argv[2];

    const std::string result_path = argv[3];

    Matrix matrix1 = Matrix::loadFromFile(matrix1_path);

    Matrix matrix2 = Matrix::loadFromFile(matrix2_path);

    auto start_time = std::chrono::high_resolution_clock::now();

    Matrix result = matrix_multiply_locality(matrix1, matrix2);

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
