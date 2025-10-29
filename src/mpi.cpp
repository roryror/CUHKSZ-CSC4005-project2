//
// Created by Yang Yufan on 2023/10/07.
// Email: yufanyang1@link.cuhk.edu.cn
//
// MPI + OpenMp + SIMD + Reordering Matrix Multiplication
//

#include <mpi.h>  // MPI Header
#include <omp.h> 
#include <immintrin.h>
#include <stdexcept>
#include <chrono>
#include "matrix.hpp"

#define MASTER 0

Matrix matrix_multiply_mpi(const Matrix& matrix1, const Matrix& matrix2, 
                           int taskid, int numtasks) {
    if (matrix1.getCols() != matrix2.getRows()) {
        throw std::invalid_argument(
            "Matrix dimensions are not compatible for multiplication.");
    }

    size_t M = matrix1.getRows(), K = matrix1.getCols(), N = matrix2.getCols();

    // 计算每个进程负责的行范围
    size_t rows_per_process = M / numtasks;
    size_t start_row = taskid * rows_per_process;
    size_t end_row = (taskid == numtasks - 1) ? M : (taskid + 1) * rows_per_process;
    size_t local_rows = end_row - start_row;

    // 创建局部结果矩阵
    Matrix local_result(local_rows, N);

    // 优化策略：分块矩阵乘法 + i-k-j循环顺序 + SIMD向量化 + OpenMP并行
    const size_t BLOCK = 32;
    
    // 并行化外层块循环
    #pragma omp parallel for schedule(dynamic)
    for (size_t ii = 0; ii < local_rows; ii += BLOCK) {
        size_t i_end = (ii + BLOCK < local_rows) ? ii + BLOCK : local_rows;
        
        for (size_t kk = 0; kk < K; kk += BLOCK) {
            size_t k_end = (kk + BLOCK < K) ? kk + BLOCK : K;
            
            for (size_t jj = 0; jj < N; jj += BLOCK) {
                size_t j_end = (jj + BLOCK < N) ? jj + BLOCK : N;
                
                // 块内计算 - i-k-j顺序 + SIMD
                for (size_t i = ii; i < i_end; ++i) {
                    int* result_row = local_result[i];
                    // 注意：这里需要访问matrix1的正确行
                    const int* a_row = matrix1[start_row + i];
                    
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

    return local_result;
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 5) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable thread_num "
            "/path/to/matrix1 /path/to/matrix2 /path/to/multiply_result\n");
    }

    // Start the MPI
    MPI_Init(&argc, &argv);
    // How many processes are running
    int numtasks;
    MPI_Comm_size(MPI_COMM_WORLD, &numtasks);
    // What's my rank?
    int taskid;
    MPI_Comm_rank(MPI_COMM_WORLD, &taskid);
    // Which node am I running on?
    int len;
    char hostname[MPI_MAX_PROCESSOR_NAME];
    MPI_Get_processor_name(hostname, &len);
    MPI_Status status;

    int thread_num = atoi(argv[1]);
    omp_set_num_threads(thread_num);

    // Read Matrix
    const std::string matrix1_path = argv[2];

    const std::string matrix2_path = argv[3];

    const std::string result_path = argv[4];

    Matrix matrix1 = Matrix::loadFromFile(matrix1_path);

    Matrix matrix2 = Matrix::loadFromFile(matrix2_path);

    size_t M = matrix1.getRows();
    size_t N = matrix2.getCols();

    auto start_time = std::chrono::high_resolution_clock::now();
    
    // 所有进程都执行计算
    Matrix local_result = matrix_multiply_mpi(matrix1, matrix2, taskid, numtasks);
    
    if (taskid == MASTER) {
        // 主进程创建完整结果矩阵
        Matrix result(M, N);
        
        // 计算每个进程的行数
        size_t rows_per_process = M / numtasks;
        
        // 复制主进程自己的结果
        size_t master_rows = rows_per_process;
        for (size_t i = 0; i < master_rows; ++i) {
            for (size_t j = 0; j < N; ++j) {
                result[i][j] = local_result[i][j];
            }
        }
        
        // 从其他进程接收结果
        for (int source = 1; source < numtasks; ++source) {
            size_t start_row = source * rows_per_process;
            size_t recv_rows = (source == numtasks - 1) ? (M - start_row) : rows_per_process;
            
            for (size_t i = 0; i < recv_rows; ++i) {
                MPI_Recv(result[start_row + i], N, MPI_INT, source, 
                        0, MPI_COMM_WORLD, &status);
            }
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        auto elapsed_time =
            std::chrono::duration_cast<std::chrono::milliseconds>(end_time -
                                                                  start_time);

        result.saveToFile(result_path);

        std::cout << "Output file to: " << result_path << std::endl;

        std::cout << "Multiplication Complete!" << std::endl;
        std::cout << "Execution Time: " << elapsed_time.count()
                  << " milliseconds" << std::endl;
    } else {
        // 非主进程发送结果给主进程
        size_t local_rows = local_result.getRows();
        for (size_t i = 0; i < local_rows; ++i) {
            MPI_Send(local_result[i], N, MPI_INT, MASTER, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return 0;
}