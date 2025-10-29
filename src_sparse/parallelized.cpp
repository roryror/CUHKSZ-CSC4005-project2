#include <omp.h>
#include <mpi.h>
#include <stdexcept>
#include <chrono>
#include <iostream>
#include "sparse_matrix.hpp"

#define MASTER 0


// compute another column and save it as a dense vector
size_t scatter(const SparseMatrix& A, SparseMatrix& C, int iCol, int beta, 
               int *w, int *x, int mark, size_t nnz){
    for (auto pos = A.start_[iCol]; pos < A.start_[iCol + 1]; ++pos){
        int iRow = A.idx_[pos];
        if (w[iRow] < mark) {
            w[iRow] = mark;
            C.idx_[nnz++] = iRow;
            x[iRow] = beta * A.val_[pos];
        }
        else x[iRow] += beta * A.val_[pos];
    }
    return nnz;
}

SparseMatrix matrix_multiply(const SparseMatrix& A, const SparseMatrix& B) {
    if (A.n_col_ != B.n_row_) {
        throw std::invalid_argument("Matrix dimensions are not compatible for multiplication.");
    }

    size_t n_row = A.n_row_, n_col = B.n_col_;
    size_t nnz_a = A.val_.size(), nnz_b = B.val_.size();

    SparseMatrix C;
    C.n_row_ = n_row;
    C.n_col_ = n_col;
    C.start_.resize(n_col + 1);
    
    // 预分配空间
    size_t estimated_nnz = nnz_a + nnz_b;
    C.ensure_nnz_room(estimated_nnz, estimated_nnz * 2);
    
    // 存储每列的nnz和数据
    std::vector<size_t> col_nnz(n_col);
    std::vector<std::vector<int>> col_idx(n_col);
    std::vector<std::vector<int>> col_val(n_col);
    
    // 并行化列循环
    #pragma omp parallel
    {
        // 每个线程有自己的workspace
        std::vector<int> w(n_row, 0);
        std::vector<int> x(n_row);
        
        #pragma omp for schedule(dynamic)
        for (size_t iCol = 0; iCol < n_col; ++iCol){
            std::vector<int> local_idx;
            std::vector<int> local_val;
            local_idx.reserve(n_row);
            
            size_t nnz = 0;
            
            // compute the new column and scatter it into a dense vector
            for (auto pos = B.start_[iCol]; pos < B.start_[iCol + 1]; ++pos) {
                int b_col = B.idx_[pos];
                int beta = B.val_[pos];
                
                for (auto a_pos = A.start_[b_col]; a_pos < A.start_[b_col + 1]; ++a_pos){
                    int iRow = A.idx_[a_pos];
                    if (w[iRow] < (int)(iCol + 1)) {
                        w[iRow] = iCol + 1;
                        local_idx.push_back(iRow);
                        x[iRow] = beta * A.val_[a_pos];
                        nnz++;
                    }
                    else {
                        x[iRow] += beta * A.val_[a_pos];
                    }
                }
            }
            
            // gather dense vector components
            local_val.reserve(nnz);
            for (auto iRow : local_idx) {
                local_val.push_back(x[iRow]);
            }
            
            col_nnz[iCol] = nnz;
            col_idx[iCol] = std::move(local_idx);
            col_val[iCol] = std::move(local_val);
        }
    }
    
    // 计算start数组
    size_t total_nnz = 0;
    C.start_[0] = 0;
    for (size_t iCol = 0; iCol < n_col; ++iCol) {
        total_nnz += col_nnz[iCol];
        C.start_[iCol + 1] = total_nnz;
    }
    
    // 分配最终空间
    C.idx_.resize(total_nnz);
    C.val_.resize(total_nnz);
    
    // 复制数据到最终结果
    #pragma omp parallel for
    for (size_t iCol = 0; iCol < n_col; ++iCol) {
        size_t start = C.start_[iCol];
        for (size_t i = 0; i < col_nnz[iCol]; ++i) {
            C.idx_[start + i] = col_idx[iCol][i];
            C.val_[start + i] = col_val[iCol][i];
        }
    }

    return C;
}


int main(int argc, char** argv) {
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

    SparseMatrix matrix1, matrix2;

    matrix1.loadFromFile(matrix1_path);
    matrix2.loadFromFile(matrix2_path);

    auto start_time = std::chrono::high_resolution_clock::now();
    
    // 所有进程执行相同的计算（稀疏矩阵的MPI分布式计算较复杂，这里使用OpenMP并行）
    SparseMatrix result = matrix_multiply(matrix1, matrix2);
    
    if (taskid == MASTER) {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto elapsed_time =
                std::chrono::duration_cast<std::chrono::milliseconds>(end_time -
                                                                      start_time);

        result.save2File(result_path);

        std::cout << "Output file to: " << result_path << std::endl;

        std::cout << "Multiplication Complete!" << std::endl;
        std::cout << "Execution Time: " << elapsed_time.count()
                  << " milliseconds" << std::endl;
    }

    MPI_Finalize();
    return 0;
}
