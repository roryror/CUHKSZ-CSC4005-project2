//
// Created by Yang Yufan on 2023/10/07.
// Email: yufanyang1@link.cuhk.edu.cn
//
// Matrix Multiplication with CUDA, for bonus
//

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <stdexcept>

#define TILE_WIDTH 32
#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Simple Matrix class for loading/saving
class Matrix {
private:
    int* data;
    size_t rows;
    size_t cols;

public:
    Matrix(size_t rows, size_t cols) : rows(rows), cols(cols) {
        data = new int[rows * cols]();
    }

    ~Matrix() {
        delete[] data;
    }

    int* getData() { return data; }
    const int* getData() const { return data; }
    size_t getRows() const { return rows; }
    size_t getCols() const { return cols; }

    int& at(size_t i, size_t j) { return data[i * cols + j]; }
    const int& at(size_t i, size_t j) const { return data[i * cols + j]; }

    static Matrix loadFromFile(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }

        size_t rows, cols;
        file >> rows >> cols;

        Matrix matrix(rows, cols);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                file >> matrix.at(i, j);
            }
        }

        file.close();
        return matrix;
    }

    void saveToFile(const std::string& filename) const {
        std::ofstream file(filename);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file for writing: " + filename);
        }

        file << rows << " " << cols << std::endl;
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                file << at(i, j);
                if (j < cols - 1) file << " ";
            }
            file << std::endl;
        }

        file.close();
    }
};

// CUDA Kernel: Tiled Matrix Multiplication with Shared Memory
__global__ void matrixMultiplyTiled(const int* A, const int* B, int* C, 
                                    int M, int K, int N) {
    __shared__ int tileA[TILE_WIDTH][TILE_WIDTH];
    __shared__ int tileB[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;

    int sum = 0;

    // Loop over tiles
    for (int t = 0; t < (K + TILE_WIDTH - 1) / TILE_WIDTH; ++t) {
        // Load tiles into shared memory
        if (row < M && t * TILE_WIDTH + tx < K)
            tileA[ty][tx] = A[row * K + t * TILE_WIDTH + tx];
        else
            tileA[ty][tx] = 0;

        if (col < N && t * TILE_WIDTH + ty < K)
            tileB[ty][tx] = B[(t * TILE_WIDTH + ty) * N + col];
        else
            tileB[ty][tx] = 0;

        __syncthreads();

        // Compute partial sum
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += tileA[ty][k] * tileB[k][tx];
        }

        __syncthreads();
    }

    // Write result
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// Host function to perform matrix multiplication using CUDA
Matrix matrixMultiplyCUDA(const Matrix& A, const Matrix& B) {
    if (A.getCols() != B.getRows()) {
        throw std::invalid_argument(
            "Matrix dimensions are not compatible for multiplication.");
    }

    size_t M = A.getRows();
    size_t K = A.getCols();
    size_t N = B.getCols();

    Matrix C(M, N);

    // Device pointers
    int *d_A, *d_B, *d_C;
    size_t sizeA = M * K * sizeof(int);
    size_t sizeB = K * N * sizeof(int);
    size_t sizeC = M * N * sizeof(int);

    // Allocate device memory
    CHECK_CUDA(cudaMalloc(&d_A, sizeA));
    CHECK_CUDA(cudaMalloc(&d_B, sizeB));
    CHECK_CUDA(cudaMalloc(&d_C, sizeC));

    // Copy data to device
    CHECK_CUDA(cudaMemcpy(d_A, A.getData(), sizeA, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, B.getData(), sizeB, cudaMemcpyHostToDevice));

    // Launch kernel
    dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
    dim3 gridDim((N + TILE_WIDTH - 1) / TILE_WIDTH, 
                 (M + TILE_WIDTH - 1) / TILE_WIDTH);

    matrixMultiplyTiled<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);

    // Check for kernel launch errors
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(C.getData(), d_C, sizeC, cudaMemcpyDeviceToHost));

    // Free device memory
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    return C;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] 
                  << " /path/to/matrix1 /path/to/matrix2 /path/to/result" 
                  << std::endl;
        return 1;
    }

    const std::string matrix1_path = argv[1];
    const std::string matrix2_path = argv[2];
    const std::string result_path = argv[3];

    try {
        // Load matrices
        Matrix A = Matrix::loadFromFile(matrix1_path);
        Matrix B = Matrix::loadFromFile(matrix2_path);

        std::cout << "Matrix A: " << A.getRows() << " x " << A.getCols() << std::endl;
        std::cout << "Matrix B: " << B.getRows() << " x " << B.getCols() << std::endl;

        // Perform multiplication
        auto start_time = std::chrono::high_resolution_clock::now();
        
        Matrix C = matrixMultiplyCUDA(A, B);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            end_time - start_time);

        // Save result
        C.saveToFile(result_path);

        std::cout << "Output file to: " << result_path << std::endl;
        std::cout << "Multiplication Complete!" << std::endl;
        std::cout << "Execution Time: " << elapsed_time.count() 
                  << " milliseconds" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
